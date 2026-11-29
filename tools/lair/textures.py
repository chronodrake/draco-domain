"""生成龙巢使用的夜景全景、晶体色带和龙卵裂纹贴图"""

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree


def read_radiance(path):
    """按浮点亮度读取高动态范围照片，并将 OpenCV 的通道顺序转换为红绿蓝"""
    data = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if data is None:
        raise ValueError(f"Cannot decode panorama {path}")
    return data[:, :, ::-1]


def save_color(path, colors):
    """将零至一范围的显示颜色保存为八位图像供 glTF 加载器读取"""
    image = Image.fromarray(np.uint8(np.clip(colors, 0, 1) * 255 + 0.5))
    if Path(path).suffix == ".jpg":
        image.save(path, quality=95, subsampling=0)
    else:
        image.save(path)


def mountain_horizon(photo):
    """在山脊所在的高度范围寻找天空到山体的亮度落差，沿经度平滑零散的误判"""
    height = photo.shape[0]
    brightness = np.log1p(photo.mean(axis=2))
    start, stop = int(height * 0.34), int(height * 0.50)
    contrast = brightness[start - 3:stop - 3] - brightness[start + 3:stop + 3]
    ridge = contrast.argmax(axis=0) + start
    return median_filter(ridge, size=15, mode="wrap")


def lunar_disc(longitude, latitude, moon_longitude, moon_latitude, source):
    """将月面经纬度照片贴到朝向观察者的球面，以斜入射光呈现月海和明暗交界线"""
    separation = longitude - moon_longitude
    radius = math.sin(0.056)
    horizontal = np.cos(latitude) * np.sin(separation) / radius
    vertical = (np.sin(latitude) * math.cos(moon_latitude)
                - np.cos(latitude) * math.sin(moon_latitude) * np.cos(separation)) / radius
    depth = np.sqrt(np.maximum(0, 1 - horizontal ** 2 - vertical ** 2))
    visible = (horizontal ** 2 + vertical ** 2 <= 1) & (np.cos(separation) > 0)
    texture = np.asarray(Image.open(source).convert("L"), dtype=np.float32) / 255
    columns = ((0.5 + np.arctan2(horizontal, depth) / (2 * math.pi)) * texture.shape[1]).astype(int)
    rows = ((0.5 - np.arcsin(np.clip(vertical, -1, 1)) / math.pi) * texture.shape[0]).astype(int)
    albedo = texture[rows.clip(0, texture.shape[0] - 1), columns % texture.shape[1]]
    sunlight = np.maximum(0, 0.42 * horizontal + 0.30 * vertical + 0.85 * depth)
    luminance = np.clip((0.25 + 1.40 * albedo) * (0.54 + 0.67 * sunlight), 0, 1)
    return visible, luminance[:, :, None] * [0.91, 0.96, 1.0]


def galactic_light(stars, longitude, latitude):
    """旋转实拍银河全景的天球坐标，使银河的尘带斜穿洞口并继续延伸到观察者身后的天空"""
    angle = longitude + 0.10
    horizontal = np.cos(latitude) * np.sin(angle)
    forward = np.cos(latitude) * np.cos(angle) * math.cos(0.20) + np.sin(latitude) * math.sin(0.20)
    vertical = np.sin(latitude) * math.cos(0.20) - np.cos(latitude) * np.cos(angle) * math.sin(0.20)
    tilted = horizontal * math.cos(0.48) + vertical * math.sin(0.48)
    altitude = vertical * math.cos(0.48) - horizontal * math.sin(0.48)
    columns = (0.5 + np.arctan2(tilted, forward) / (2 * math.pi)) * stars.shape[1]
    rows = (0.5 - np.arcsin(np.clip(altitude, -1, 1)) / math.pi) * stars.shape[0]
    sampled = cv2.remap(stars, columns.astype(np.float32), rows.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    return sampled.astype(np.float32) / 255


def make_panorama(source, destination):
    """把实拍星野、远山和月面合成为环绕视点的完整天空，使转身和水面反射仍有连续背景"""
    night = read_radiance(source / "dragon-night.hdr")
    mountains = read_radiance(source / "dragon-alps.hdr")
    height, width = night.shape[:2]
    night = np.roll(night, width // 3, axis=1)
    mountains = np.roll(mountains, int(width * 0.18), axis=1)
    stars = np.asarray(Image.open(source / "eyrie-milky-way.jpg").convert("RGB"))
    # 以云和晴空的蓝红通道比例提取云层，只让薄云遮住部分星光与月面
    daylight = read_radiance(source / "eyrie-clouds.hdr")
    cloud_density = np.clip((daylight[:, :, 0] / np.maximum(daylight[:, :, 2], 0.01) - 0.36) * 1.6, 0, 1)
    cloud_density = cv2.resize(cloud_density, (width, height), interpolation=cv2.INTER_LINEAR)
    cloud_density = np.roll(cloud_density, (int(height * 0.055), int(width * 0.19)), axis=(0, 1))
    # 将远山压到洞口下沿，在山脊上方保留一层浅蓝色空气透视
    horizon = mountain_horizon(mountains)
    original_rows = np.clip((np.arange(height) - height * 0.51) / 0.34 + height * 0.50, 0, height - 1).astype(int)
    terrain_reference = np.percentile(np.log1p(mountains[::8, ::8].mean(axis=2)), 80)
    pixels = np.empty((height, width, 3), dtype=np.uint8)
    for first in range(0, height, 128):
        last = min(first + 128, height)
        pixels[first:last] = panorama_rows(night, mountains, stars, cloud_density, horizon, original_rows,
                                           terrain_reference, first, last, source)
    Image.fromarray(pixels).save(destination, quality=95, subsampling=0)


def panorama_rows(night, mountains, stars, cloud_density, horizon, original_rows, terrain_reference, first, last, source):
    """一次计算一条水平区域的星野、月盘、薄云与远山，让制作全景图时的临时内存保持稳定"""
    height, width = night.shape[:2]
    # 压低远处地面灯光的亮度，同时保留银河中星点与暗尘带的差异
    luminance = np.maximum(night[first:last].mean(axis=2), 0.001)
    brightness = np.clip(0.22 + 0.21 * np.log2(luminance + 0.44), 0.07, 0.74)
    sky = brightness[:, :, None] * np.array([0.58, 0.81, 1.15], dtype=np.float32)
    latitude = (0.5 - (np.arange(first, last, dtype=np.float32)[:, None] + 0.5) / height) * math.pi
    longitude = ((np.arange(width, dtype=np.float32)[None, :] + 0.5) / width - 0.5) * 2 * math.pi
    moon_longitude, moon_latitude = 0.18, 0.174
    cosine = (np.sin(latitude) * math.sin(moon_latitude)
              + np.cos(latitude) * math.cos(moon_latitude) * np.cos(longitude - moon_longitude))
    distance = np.arccos(np.clip(cosine, -1, 1))
    halo = 0.23 * np.exp(-distance * 8.0) + 0.11 * np.exp(-distance * 2.8)
    sky += halo[:, :, None] * [0.59, 0.81, 1.0]
    sky += galactic_light(stars, longitude, latitude) * [0.42, 0.41, 0.45]
    sky += np.exp(-np.abs(latitude) * 9)[:, :, None] * [0.12, 0.14, 0.17]
    visible, moon = lunar_disc(longitude, latitude, moon_longitude, moon_latitude, source / "dragon-lunar.jpg")
    sky[visible] = moon[visible]
    density = cloud_density[first:last] * np.clip(latitude * 12, 0, 1)
    cloud_color = (0.18 + 0.45 * np.exp(-distance * 4))[:, :, None] * [0.66, 0.77, 1.0]
    opacity = (density * 0.55)[:, :, None]
    sky = sky * (1 - opacity) + cloud_color * opacity

    terrain = np.log1p(mountains[original_rows[first:last]].mean(axis=2))
    terrain = np.clip(terrain / terrain_reference, 0, 1.8)
    tint = terrain[:, :, None] * [0.063, 0.090, 0.115] + [0.13, 0.19, 0.25]
    transition = np.clip((original_rows[first:last, None] - horizon + 2) / 4, 0, 1)[:, :, None]
    return np.uint8(np.clip(sky * (1 - transition) + tint * transition, 0, 1) * 255 + 0.5)


def random_field(generator, size, scales):
    """将多个尺度的平滑随机纹理叠加，形成岩层、矿物斑点与鳞片的色差"""
    result = np.zeros((size, size), dtype=np.float32)
    for cells, strength in scales:
        samples = generator.standard_normal((cells, cells)).astype(np.float32)
        result += strength * cv2.resize(samples, (size, size), interpolation=cv2.INTER_CUBIC)
    return result


def make_egg_shell(folder):
    """用相邻矿物晶粒之间的距离差生成细裂纹，将表面颜色和透出的橙金光分别存图"""
    size = 512
    generator = np.random.default_rng(27)
    horizontal, vertical = np.meshgrid(np.arange(size) / size, np.arange(size) / size)
    warp = random_field(generator, size, [(8, 0.014), (40, 0.004)])
    points = np.column_stack([(horizontal + warp).ravel(), (vertical + warp * 0.6).ravel()]) % 1
    seeds = generator.random((125, 2))
    distance, neighbors = cKDTree(seeds, boxsize=1).query(points, k=2)
    gap = (distance[:, 1] - distance[:, 0]).reshape(size, size)
    crack = np.exp(-gap * 460)
    patch = generator.uniform(0.5, 1.2, len(seeds))[neighbors[:, 0]].reshape(size, size)
    shell = patch[:, :, None] * np.array([0.35, 0.20, 0.16])
    shell += crack[:, :, None] * [0.55, 0.35, 0.13]
    save_color(folder / "shell.png", shell)
    save_color(folder / "shell-emission.png", np.repeat(crack[:, :, None], 3, axis=2))


def make_crystal_faces(folder):
    """沿晶柱的长度叠加矿物色带与细小内含物，把晶尖和边缘渗出的冷光单独存成贴图"""
    generator = np.random.default_rng(84)
    across, depth = np.meshgrid(np.linspace(0, 1, 256), np.linspace(0, 1, 256))
    irregular = random_field(generator, 256, [(9, 0.13), (33, 0.06), (130, 0.025)])
    bands = 0.5 + 0.5 * np.sin(depth * 49 + across * 3.2 + irregular * 4)
    factor = np.clip(0.24 + 0.49 * (1 - depth) + 0.12 * bands + irregular, 0, 1)
    color = factor[:, :, None] * [0.50, 0.82, 0.89] + [0.10, 0.13, 0.16]
    edge = np.exp(-np.minimum(across, 1 - across) * 23)
    glow = np.clip(0.06 + 0.74 * (1 - depth) ** 3 + 0.29 * edge + irregular * 0.7, 0, 1)
    save_color(folder / "mineral.png", color)
    save_color(folder / "mineral-glow.png", np.repeat(glow[:, :, None], 3, axis=2))

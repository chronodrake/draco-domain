"""从实测龙模型和摄影素材重新生成月夜龙巢，查看器运行时直接读取已生成的场景"""

import argparse
import math
import shutil
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

from geometry import MeshGroup, SceneFile, grid_triangles, tube, unit
from guardian import place_guardian
from textures import make_crystal_faces, make_egg_shell, make_panorama


SOURCES = {
    "eyrie-milky-way.jpg": "https://cdn.eso.org/images/large/eso0932a.jpg",
    "winged-guardian.glb": "https://assets.babylonjs.com/meshes/tarisland_dragon/tarisland_dragon_high_poly.glb",
    "eyrie-clouds.hdr": "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/kloofendal_48d_partly_cloudy_puresky_2k.hdr",
    "dragon-lunar.jpg": "https://svs.gsfc.nasa.gov/vis/a000000/a004700/a004720/lroc_color_poles_1k.jpg",
    "dragon-alps.hdr": "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/4k/alps_field_4k.hdr",
    "dragon-night.hdr": "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/4k/qwantani_night_4k.hdr",
    "dragon-rock.jpg": "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/rock_face_03/rock_face_03_diff_1k.jpg",
    "dragon-rock-normal.jpg": "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/rock_face_03/rock_face_03_nor_gl_1k.jpg",
}


def prepare_sources(cache):
    """按公开地址取得缺少的原始素材，下载完成后才将临时文件加入可复用的缓存"""
    cache.mkdir(parents=True, exist_ok=True)
    for name, address in SOURCES.items():
        destination = cache / name
        if not destination.exists():
            pending = destination.with_suffix(".download")
            urlretrieve(address, pending)
            pending.replace(destination)


def stone_geometry(generator, center, extent, crown=0.75, lean=(0, 0), sides=24):
    """沿不规则岩层叠出侧壁和顶部，crown 控制顶面宽度，lean 给出顶部相对根部的水平偏移"""
    angles = np.arange(sides + 1) * 2 * math.pi / sides
    phase = generator.uniform(0, 2 * math.pi, 6)
    outline = 1 + 0.10 * np.cos(3 * angles + phase[0]) + 0.07 * np.sin(5 * angles + phase[1])
    outline += 0.06 * np.sin(8 * angles + phase[2])
    heights = [-0.10, 0.02, 0.13, 0.23, 0.35, 0.43, 0.57, 0.62, 0.76, 0.83, 0.94, 1.0, 1.02]
    edges = [0.80, 1.04, 1.06, 0.99, 1.02, 0.97, 1.03, 0.97, 0.99, 0.93, 0.96, 0.78, 0.004]
    vertices = []
    for height, edge in zip(heights, edges):
        taper = 1 + (crown - 1) * max(height, 0)
        radius = outline * taper * edge
        radius += 0.055 * taper * np.sin(6 * angles + height * 3.8 + phase[3]) * edge
        rock_height = height + edge * (0.052 * np.sin(angles * 3 + phase[4]) + 0.072 * np.cos(angles + phase[5]))
        vertices.extend(np.column_stack([extent[0] * radius * np.cos(angles) + lean[0] * height,
                                         extent[1] * rock_height,
                                         extent[2] * radius * np.sin(angles) + lean[1] * height]) + center)
    return np.asarray(vertices), grid_triangles(len(heights), sides + 1)


def textured_stone(group, generator, center, extent, crown=0.75, lean=(0, 0), sides=24):
    """按每个岩面的主要朝向展开实拍纹理，让峭壁与岩台顶面都保有正确的纹理比例"""
    positions, triangles = stone_geometry(generator, center, extent, crown, lean, sides)
    first, second, third = positions[triangles].transpose(1, 0, 2)
    face_normals = np.cross(second - first, third - first)
    planes = np.abs(face_normals).argmax(axis=1)
    for axis, projection in enumerate(([2, 1], [0, 2], [0, 1])):
        chosen = triangles[planes == axis]
        if len(chosen):
            unique, remapped = np.unique(chosen, return_inverse=True)
            vertices = positions[unique]
            group.append(vertices, remapped.reshape(-1, 3), vertices[:, projection] / 1.85)


def cavern(scene, generator, materials):
    """将中央承重岩台、左右洞壁、垂挂岩牙与浅滩碎石分层布置，洞口中央留出星空和龙的剪影"""
    platform, walls, pebbles = MeshGroup(), MeshGroup(), MeshGroup()
    textured_stone(platform, generator, [-0.6, -0.68, -0.50], [5.5, 1.68, 3.3], 0.88, sides=54)
    textured_stone(platform, generator, [-3.9, -0.65, 1.65], [2.5, 1.28, 2.05], 0.88, sides=40)
    platform.submit(scene, "Basalt shelf | nesting ground", materials["shelf"])

    for side in [-1, 1]:
        for index in range(17):
            depth = -10.0 + index * 0.98
            width = generator.uniform(1.6, 3.0)
            horizontal = side * (8.0 + 0.23 * abs(depth) + generator.uniform(-0.8, 0.8))
            height = generator.uniform(4.4, 8.7)
            textured_stone(walls, generator, [horizontal, -1.2, depth], [width, height, width * 0.77],
                           generator.uniform(0.32, 0.82), (generator.uniform(-0.85, 0.85), 0))
        for index in range(16):
            horizontal = side * generator.uniform(5.0, 9.0)
            depth = generator.uniform(-4, 7)
            ceiling = 8.0 + 0.32 * (8 - abs(horizontal))
            textured_stone(walls, generator, [horizontal, ceiling, depth],
                           [generator.uniform(1.0, 2.8), -generator.uniform(2.2, 4.7), generator.uniform(0.8, 1.9)],
                           generator.uniform(0.04, 0.25), (0.5 * side, 0))
    # 洞顶横跨近景上沿，从侧面观察可以看见岩棚下面的悬垂结构
    textured_stone(walls, generator, [-4.0, 8.4, 5.3], [5.1, 2.2, 2.5], 0.82, sides=34)
    textured_stone(walls, generator, [4.8, 8.7, 4.5], [4.9, 2.4, 2.3], 0.83, sides=34)
    walls.submit(scene, "Cavern | fractured limestone and hanging teeth", materials["wall"])

    for index in range(165):
        horizontal = generator.uniform(-10, 10)
        depth = generator.uniform(-9, 7)
        if abs(horizontal) < 2.8 and depth > 3:
            continue
        size = generator.uniform(0.09, 0.62)
        textured_stone(pebbles, generator, [horizontal, -0.48, depth], [1.4 * size, size, size], 0.62, sides=10)
    pebbles.submit(scene, "Tidal shallows | broken rock", materials["shelf"])


def water(scene, material):
    """在水面叠加斜向涟漪和绕岩台扩散的圆波，使月光高光沿不同的波峰断续出现"""
    horizontal, depth = np.meshgrid(np.linspace(-22, 22, 281), np.concatenate([np.linspace(-62, -14, 49), np.linspace(-13.8, 18, 211)]))
    radius = np.hypot(horizontal + 2.1, depth - 1.5)
    height = -0.29 + 0.018 * np.sin(depth * 4.4 + 0.95 * np.sin(horizontal * 1.13 + depth * 0.47) + 0.24 * horizontal)
    height += 0.011 * np.sin(horizontal * 3.9 + depth * 2.2)
    height += 0.016 * np.sin(depth * 2.1 + horizontal * 1.1) + 0.016 * np.sin(radius * 7.4) * np.exp(-radius * 0.18)
    positions = np.column_stack([horizontal.ravel(), height.ravel(), depth.ravel()])
    scene.mesh("Moon pool | rippled water", material, positions, grid_triangles(*height.shape))


def egg(scene, name, center, radius, material, tilt):
    """沿经纬线生成上窄下宽的卵壳，为裂纹贴图保留完整的一圈纹理坐标"""
    angles, latitude = np.meshgrid(np.linspace(0, 2 * math.pi, 65), np.linspace(-math.pi / 2, math.pi / 2, 33))
    cross_section = np.cos(latitude) * (1 - 0.19 * np.sin(latitude)) * radius
    vertical = np.sin(latitude) * radius * 1.48
    horizontal = cross_section * np.cos(angles)
    positions = np.column_stack([(horizontal * math.cos(tilt) - vertical * math.sin(tilt)).ravel(),
                                 (horizontal * math.sin(tilt) + vertical * math.cos(tilt)).ravel(),
                                 (cross_section * np.sin(angles)).ravel()]) + center
    coordinates = np.column_stack([angles.ravel() / (2 * math.pi), 0.5 - latitude.ravel() / math.pi])
    scene.mesh(name, material, positions, grid_triangles(*angles.shape), coordinates)


def nesting_site(scene, generator, materials):
    """用多圈交错的枯枝围住三枚不同大小的龙卵，在岩台前缘形成暖色视觉焦点"""
    sticks = MeshGroup()
    for index in range(125):
        angle = generator.uniform(-math.pi, math.pi)
        span = generator.uniform(0.48, 1.35)
        arc = np.linspace(angle, angle + span, 10)
        spread = generator.uniform(0.83, 1.25)
        horizontal = -3.15 + 1.48 * spread * np.cos(arc)
        depth = 2.1 + 0.92 * spread * np.sin(arc)
        height = 0.76 + 0.48 * (spread - 0.83) + generator.uniform(-0.07, 0.08) + 0.07 * np.sin(arc * 4 + index)
        curve = np.column_stack([horizontal, height, depth])
        thickness = generator.uniform(0.022, 0.059)
        tube(sticks, curve, np.linspace(thickness, 0.009, len(arc)), 6)
    sticks.submit(scene, "Brood nest | woven roots", materials["wood"])
    egg(scene, "First ember egg", [-3.54, 1.30, 2.17], 0.48, materials["egg"], 0.14)
    egg(scene, "Second ember egg", [-2.70, 1.23, 2.32], 0.39, materials["egg"], -0.18)
    egg(scene, "Third ember egg", [-3.06, 1.38, 1.67], 0.46, materials["egg"], -0.08)


def crystal(group, foot, direction, radius, length, rotation):
    """用六个明确分开的棱面构成晶柱，并把尖端推向晶体生长方向"""
    forward = unit(direction)
    across = unit(np.cross(forward, [0, 0, 1]))
    second = np.cross(forward, across)
    sides = np.arange(6) * math.pi / 3 + rotation
    offsets = radius * (np.outer(np.cos(sides), across) + np.outer(np.sin(sides), second))
    foot = np.array(foot)
    shoulder = foot + forward * length * 0.75
    tip = foot + forward * length
    for index in range(6):
        first, following = offsets[index], offsets[(index + 1) % 6]
        group.append([foot + first * 0.75, foot + following * 0.75, shoulder + following, shoulder + first],
                     [[0, 1, 2], [2, 3, 0]], [[0, 1], [1, 1], [1, 0.22], [0, 0.22]])
        group.append([shoulder + first, shoulder + following, tip], [[0, 1, 2]], [[0, 0.22], [1, 0.22], [0.5, 0]])


def mineral_beds(scene, generator, materials):
    """把大小不同的晶柱集中在岩层裂隙，让晶尖的冷光在两侧洞壁上留下局部照明"""
    bed = MeshGroup()
    for horizontal, vertical, depth, scale in [(5.3, 0.06, 2.5, 1), (-5.7, 0.2, -0.8, 0.75),
                                                (3.7, 0.6, -1.5, 0.55), (6.3, 0, 4.2, 0.42),
                                                (-5.8, 0, 3.9, 0.50)]:
        for index in range(23):
            angle = generator.uniform(0, 2 * math.pi)
            spread = generator.uniform(0, 1)
            offset = np.array([math.cos(angle), 0, math.sin(angle)]) * spread
            foot = [horizontal, vertical, depth] + offset * scale * 0.7
            direction = offset + [0, generator.uniform(0.8, 1.7), 0]
            length = scale * (1.75 - spread) * generator.uniform(0.6, 1.2)
            crystal(bed, foot, direction, length * generator.uniform(0.07, 0.14), length, angle)
    bed.submit(scene, "Mineral seams | aquamarine", materials["crystal"])


def ferns(scene, generator, material):
    """沿湿岩边缘种植羽状蕨叶，在每根弯曲叶轴两侧排列逐渐缩短的小叶"""
    leaves = MeshGroup()
    for horizontal, vertical, depth, scale in [(-5.3, 0.1, 3.2, 1), (4.6, 0.4, 2.0, 0.85),
                                                (5.4, 0.0, 4.9, 1.2), (-5.2, 0.1, 5.3, 1.15),
                                                (2.65, 0.75, 1.3, 0.67), (-4.8, 0.45, -1.8, 0.68)]:
        for frond in range(17):
            angle = generator.uniform(0, 2 * math.pi)
            forward = np.array([math.cos(angle), 0, math.sin(angle)])
            lateral = np.array([-forward[2], 0, forward[0]])
            length = scale * generator.uniform(0.55, 1.70)
            progress = np.linspace(0, 1, 20)
            curve = np.array([horizontal, vertical, depth]) + np.outer(progress, forward) * length
            curve[:, 1] += length * (1.5 * progress - 0.98 * progress ** 2)
            tube(leaves, curve, np.linspace(0.018, 0.002, len(curve)), 5)
            for step in range(2, len(curve) - 1):
                fraction = progress[step]
                blade = length * (0.035 + 0.18 * math.sin(fraction * math.pi))
                for sign in [-1, 1]:
                    base = curve[step]
                    tip = base + blade * (lateral * sign + forward * 0.48 + [0, 0.19, 0])
                    middle = (base + tip) * 0.5 + [0, blade * 0.14, 0]
                    leaves.append([base, middle + forward * blade * 0.16, tip, middle - forward * blade * 0.16],
                                  [[0, 1, 2], [0, 2, 3]])
    leaves.submit(scene, "Waterline | silver ferns", material)


def roots_and_embers(scene, generator, materials):
    """沿上方岩缝垂下逐渐分叉的根须，在温暖的卵巢上方布置具有空间深度的细小余烬"""
    roots, embers = MeshGroup(), MeshGroup()
    for side in [-1, 1]:
        for index in range(28):
            base = np.array([side * generator.uniform(4.3, 7.2), generator.uniform(7.9, 9.1), generator.uniform(1.4, 4.8)])
            distance = generator.uniform(1.6, 4.1)
            progress = np.linspace(0, 1, 15)
            curve = np.tile(base, (len(progress), 1))
            curve[:, 1] -= distance * progress
            curve[:, 0] += 0.28 * np.sin(progress * 7 + index) + side * 0.55 * progress
            curve[:, 2] += 0.19 * np.sin(progress * 6 + index)
            tube(roots, curve, np.linspace(0.043, 0.003, len(curve)), 6)
            branch = curve[7:].copy()
            branch[:, 0] += np.linspace(0, generator.uniform(-0.34, 0.34), len(branch))
            tube(roots, branch, np.linspace(0.018, 0.002, len(branch)), 5)
    roots.submit(scene, "Roof fissures | hanging roots", materials["wood"])
    for index in range(65):
        height = generator.uniform(0.25, 2.75)
        center = np.array([-3.15 + generator.normal(0, 0.39) + 0.13 * height,
                           1.55 + height, 2.12 + generator.normal(0, 0.32)])
        spread = generator.uniform(0.005, 0.018)
        crystal(embers, center, [0.13, 1, 0.07], spread, spread * 2.8, index)
    embers.submit(scene, "Ember clutch | airborne sparks", materials["embers"])


def build(cache, output):
    """完成材质、地形、生物与灯光的装配，最后将开场相机和月夜全景一同写入场景"""
    prepare_sources(cache)
    scene = SceneFile(output)
    scene.document["asset"]["copyright"] = "Dragon by Doctor A. (CC BY 4.0); Milky Way by ESO/S. Brunier; see CREDITS.md"
    generator = np.random.default_rng(830)
    for source, target in [("dragon-rock.jpg", "limestone.jpg"), ("dragon-rock-normal.jpg", "limestone-normal.jpg")]:
        shutil.copyfile(cache / source, output / target)
    make_panorama(cache, output / "moonrise.jpg")
    make_egg_shell(output)
    make_crystal_faces(output)
    scene.document["scenes"][0]["extras"]["environmentTexture"] = scene.texture("moonrise.jpg")
    scene.document["scenes"][0]["extras"]["bloom"] = True
    rock, normal = scene.texture("limestone.jpg"), scene.texture("limestone-normal.jpg")
    materials = {
        "wall": scene.material("Cool wet limestone", [0.27, 0.39, 0.48], 0.16, 0.53, rock, normal),
        "shelf": scene.material("Iron-bearing basalt", [0.36, 0.39, 0.38], 0.21, 0.43, rock, normal),
        "wood": scene.material("Worn root bark", [0.28, 0.13, 0.046], 0.09, 0.61, rock),
        "egg": scene.material("Obsidian | incandescent fissures", [0.9, 0.78, 0.65], 0.48, 0.34,
                              scene.texture("shell.png"), emission=[1, 0.30, 0.036], glow=scene.texture("shell-emission.png")),
        "crystal": scene.material("Aquamarine | luminous facets", [0.20, 0.39, 0.47], 0.42, 0.32,
                                  scene.texture("mineral.png"), emission=[0.09, 0.37, 0.43], glow=scene.texture("mineral-glow.png")),
        "embers": scene.material("Cooling embers", [0.50, 0.16, 0.04], 0, 0.72, emission=[1, 0.38, 0.055]),
        "ferns": scene.material("Fern cuticle", [0.08, 0.20, 0.11], 0.19, 0.48),
        "water": scene.material("Deep mineral water", [0.018, 0.041, 0.060], 0.06, 0.22),
    }
    place_guardian(scene, cache, output)
    cavern(scene, generator, materials)
    water(scene, materials["water"])
    nesting_site(scene, generator, materials)
    mineral_beds(scene, generator, materials)
    ferns(scene, generator, materials["ferns"])
    roots_and_embers(scene, generator, materials)

    scene.light("Moon | silver rim", "directional", [0, 0, 0], [0.51, 0.73, 1], 1.45, [-0.18, -0.17, 0.97])
    scene.light("Skylight through the upper cleft", "spot", [-2.7, 6.6, 7.7], [0.76, 0.84, 1], 290,
                [0.30, -0.32, -0.90], reach=19, cone=(23, 48))
    scene.light("Ember clutch", "point", [-3.6, 2.38, 3.2], [1, 0.36, 0.10], 29, reach=10)
    scene.light("Light under the right mineral seam", "point", [4.9, 2.0, 2.7], [0.23, 0.66, 0.88], 19, reach=8)
    scene.light("Blue fissure beyond the tail", "spot", [3.3, 5.8, -3.7], [0.34, 0.62, 1], 230,
                [-0.30, -0.50, 0.81], reach=12, cone=(21, 44))
    scene.camera([0.15, 4.05, 14.4], [-0.10, 2.85, -0.2], 41)
    scene.save()


def main():
    """接受可复用的素材缓存目录和输出目录，默认输出到渲染器随程序部署的资源树"""
    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=project / "build" / "eyrie-sources")
    parser.add_argument("--output", type=Path, default=project / "assets" / "scenes" / "moonlit-eyrie")
    arguments = parser.parse_args()
    build(arguments.cache, arguments.output)


if __name__ == "__main__":
    main()

"""从有翼龙的公开 glTF 模型采样抬爪姿态，将双翼、皮肤和原作纹理交给已有的静态网格入口"""

import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp


class DragonAsset:
    """读取一个 GLB 容器中的场景描述和二进制数据，保留原作者的骨骼层级与表面坐标"""

    def __init__(self, path):
        """检查文件头并定位 JSON 场景段与二进制资源段"""
        data = Path(path).read_bytes()
        magic, version, byte_count = struct.unpack_from("<4sII", data)
        if magic != b"glTF" or version != 2 or byte_count != len(data):
            raise ValueError("Expected a complete glTF 2 binary model")
        length, kind = struct.unpack_from("<I4s", data, 12)
        if kind != b"JSON":
            raise ValueError("Missing glTF scene description")
        self.document = json.loads(data[20:20 + length])
        self.binary = memoryview(data)[28 + length:]

    def values(self, number):
        """依据元素类型、起点和跨距读取属性，兼容顶点属性交错保存的情况"""
        attribute = self.document["accessors"][number]
        region = self.document["bufferViews"][attribute["bufferView"]]
        dimensions = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
        types = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
        dtype = np.dtype(types[attribute["componentType"]])
        width = dimensions[attribute["type"]]
        offset = region.get("byteOffset", 0) + attribute.get("byteOffset", 0)
        stride = region.get("byteStride", dtype.itemsize * width)
        return np.ndarray((attribute["count"], width), dtype, self.binary, offset, (stride, dtype.itemsize))

    def image(self, texture, destination):
        """按材质的纹理编号提取内嵌图片，以无损格式保留手绘配色和鳞片微表面朝向"""
        image_number = self.document["textures"][texture]["source"]
        region = self.document["bufferViews"][self.document["images"][image_number]["bufferView"]]
        start = region.get("byteOffset", 0)
        with Image.open(io.BytesIO(self.binary[start:start + region["byteLength"]])) as image:
            image.convert("RGB").save(destination)

    def pose(self, clip, fraction):
        """在指定动作的起止时间之间取样，平移和缩放线性插值，旋转沿最短圆弧插值"""
        nodes = [node.copy() for node in self.document["nodes"]]
        animation = next(entry for entry in self.document["animations"] if entry["name"] == clip)
        times = [self.values(sampler["input"]).ravel() for sampler in animation["samplers"]]
        start = min(keys[0] for keys in times)
        end = max(keys[-1] for keys in times)
        sample = start + fraction * (end - start)
        for channel in animation["channels"]:
            number = channel["sampler"]
            sampler = animation["samplers"][number]
            keys, values = times[number], self.values(sampler["output"])
            target = channel["target"]
            path = target["path"]
            upper = min(len(keys) - 1, int(np.searchsorted(keys, sample)))
            lower = max(0, upper - 1)
            if lower == upper or sample >= keys[-1]:
                value = values[upper]
            elif path == "rotation":
                rotations = Rotation.from_quat(values[[lower, upper]])
                value = Slerp(keys[[lower, upper]], rotations)(sample).as_quat()
            else:
                weight = (sample - keys[lower]) / (keys[upper] - keys[lower])
                value = (1 - weight) * values[lower] + weight * values[upper]
            nodes[target["node"]][path] = value

        world = [None] * len(nodes)
        roots = self.document["scenes"][self.document["scene"]]["nodes"]
        pending = [(index, np.eye(4)) for index in roots]
        while pending:
            index, parent = pending.pop()
            node = nodes[index]
            if "matrix" in node:
                local = np.asarray(node["matrix"]).reshape(4, 4).T
            else:
                local = np.eye(4)
                rotation = Rotation.from_quat(node.get("rotation", [0, 0, 0, 1])).as_matrix()
                local[:3, :3] = rotation @ np.diag(node.get("scale", [1, 1, 1]))
                local[:3, 3] = node.get("translation", [0, 0, 0])
            world[index] = parent @ local
            pending.extend((child, world[index]) for child in node.get("children", []))
        return world

    def skin(self, clip, fraction):
        """按顶点所受各骨骼的权重合成变换，将选定姿态永久写入本次导出的顶点与法线"""
        world = self.pose(clip, fraction)
        result = []
        for node in self.document["nodes"]:
            if "mesh" not in node:
                continue
            skin = self.document["skins"][node["skin"]]
            inverse_bind = self.values(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
            bones = np.array([world[index] for index in skin["joints"]]) @ inverse_bind
            for primitive in self.document["meshes"][node["mesh"]]["primitives"]:
                attributes = primitive["attributes"]
                joints, weights = self.values(attributes["JOINTS_0"]), self.values(attributes["WEIGHTS_0"])
                transforms = (bones[joints] * weights[:, :, None, None]).sum(axis=1)
                positions = self.values(attributes["POSITION"])
                normals = self.values(attributes["NORMAL"])
                linear = transforms[:, :3, :3]
                positions = (linear @ positions[:, :, None])[:, :, 0] + transforms[:, :3, 3]
                normals = (np.linalg.inv(linear).transpose(0, 2, 1) @ normals[:, :, None])[:, :, 0]
                normals /= np.linalg.norm(normals, axis=1)[:, None]
                result.append((primitive, positions, normals))
        return result


def place_guardian(scene, cache, output):
    """让有翼西方龙朝向洞口，在写入网格前调整姿态、整体比例、足底高度和两套贴图坐标"""
    asset = DragonAsset(cache / "winged-guardian.glb")
    parts = asset.skin("Qishilong_attack01", 0.28)
    # 世界坐标中竖直方向为 Y 轴，水平旋转让近侧眼睛、翼膜与尾部在同一镜头内可辨
    rotation = Rotation.from_euler("y", -18, degrees=True).as_matrix()
    combined = np.concatenate([positions @ rotation.T for primitive, positions, normals in parts])
    minimum, maximum = combined.min(axis=0), combined.max(axis=0)
    scale = 8.65 / (maximum[0] - minimum[0])
    pivot = [(minimum[0] + maximum[0]) * 0.5, minimum[1], (minimum[2] + maximum[2]) * 0.5]
    for primitive, positions, normals in parts:
        index = primitive["material"]
        source = asset.document["materials"][index]
        surface = source["extensions"]["KHR_materials_pbrSpecularGlossiness"]
        label = "wings" if index == 0 else "body"
        color_file, normal_file = f"guardian-{label}.png", f"guardian-{label}-normal.png"
        asset.image(surface["diffuseTexture"]["index"], output / color_file)
        asset.image(source["normalTexture"]["index"], output / normal_file)
        material = scene.material(f"Tarisland dragon | {label}", [1, 1, 1], 0.10, 0.48,
                                  scene.texture(color_file), scene.texture(normal_file))
        scene.document["materials"][material]["normalTexture"]["texCoord"] = source["normalTexture"].get("texCoord", 0)
        positions = (positions @ rotation.T - pivot) * scale + [0.48, 1.02, -1.48]
        attributes = primitive["attributes"]
        scene.mesh(f"Brood guardian | {label}", material, positions, asset.values(primitive["indices"]).reshape(-1, 3),
                   asset.values(attributes["TEXCOORD_0"]), normals @ rotation.T, asset.values(attributes["TEXCOORD_1"]))

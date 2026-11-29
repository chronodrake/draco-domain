"""把场景造型写入标准 glTF 网格，坐标单位为米，竖直方向为 Y 轴"""

import json
import math
from pathlib import Path

import numpy as np


class SceneFile:
    """把共享材质、纹理、灯光和网格组织为一份可修改的场景描述与一份顶点文件"""

    def __init__(self, folder):
        """建立空场景，并在内存中保留二进制顶点数据直到所有物体完成建模"""
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.binary = bytearray()
        self.lights = []
        self.document = {
            "asset": {"version": "2.0", "generator": "Dragon Renderer | Moonlit Eyrie"},
            "scene": 0, "scenes": [{"name": "Moonlit Eyrie", "nodes": [], "extras": {}}],
            "nodes": [], "meshes": [], "materials": [], "images": [], "textures": [],
            "accessors": [], "bufferViews": [], "cameras": [],
            "extensionsUsed": ["KHR_lights_punctual"],
            "extensions": {"KHR_lights_punctual": {"lights": self.lights}},
        }

    def texture(self, filename):
        """登记场景目录内的一张图像，返回材质或天空可以引用的纹理编号"""
        number = len(self.document["images"])
        self.document["images"].append({"uri": filename})
        self.document["textures"].append({"source": number})
        return number

    def material(self, name, color, metal, roughness, diffuse=None, normal=None, emission=None, glow=None):
        """记录基础颜色、金属比例、表面粗糙程度，以及作用于该表面的贴图"""
        surface = {"baseColorFactor": [*color, 1], "metallicFactor": metal, "roughnessFactor": roughness}
        material = {"name": name, "pbrMetallicRoughness": surface}
        if diffuse is not None:
            surface["baseColorTexture"] = {"index": diffuse}
        if normal is not None:
            material["normalTexture"] = {"index": normal, "scale": 0.60}
        if emission is not None:
            material["emissiveFactor"] = emission
        if glow is not None:
            material["emissiveTexture"] = {"index": glow}
        self.document["materials"].append(material)
        return len(self.document["materials"]) - 1

    def attribute(self, values, element_type, dimensions, bounds=False):
        """把相同类型的顶点属性连续存入二进制文件，返回描述其位置和数量的编号"""
        data = np.asarray(values, dtype="<u4" if element_type == 5125 else "<f4")
        start = len(self.binary)
        self.binary.extend(data.tobytes())
        view = len(self.document["bufferViews"])
        self.document["bufferViews"].append({"buffer": 0, "byteOffset": start, "byteLength": data.nbytes})
        descriptor = {"bufferView": view, "componentType": element_type, "count": len(data), "type": dimensions}
        if bounds:
            descriptor.update(min=data.min(axis=0).tolist(), max=data.max(axis=0).tolist())
        self.document["accessors"].append(descriptor)
        return len(self.document["accessors"]) - 1

    def node(self, description):
        """把一个拥有世界坐标的物体或灯加入默认场景的根节点列表"""
        self.document["scenes"][0]["nodes"].append(len(self.document["nodes"]))
        self.document["nodes"].append(description)

    def mesh(self, name, material, positions, triangles, coordinates=None, normals=None, second_coordinates=None):
        """将一组共享表面的三角形提交给场景，省略法线时由渲染器按三角形面积计算"""
        attributes = {"POSITION": self.attribute(positions, 5126, "VEC3", bounds=True)}
        if coordinates is not None:
            attributes["TEXCOORD_0"] = self.attribute(coordinates, 5126, "VEC2")
        if second_coordinates is not None:
            attributes["TEXCOORD_1"] = self.attribute(second_coordinates, 5126, "VEC2")
        if normals is not None:
            attributes["NORMAL"] = self.attribute(normals, 5126, "VEC3")
        indices = self.attribute(np.asarray(triangles).ravel(), 5125, "SCALAR")
        primitive = {"attributes": attributes, "indices": indices, "material": material, "mode": 4}
        self.node({"name": name, "mesh": len(self.document["meshes"])})
        self.document["meshes"].append({"name": name, "primitives": [primitive]})

    def light(self, name, kind, position, color, intensity, direction=None, reach=None, cone=None):
        """写入 glTF 灯光，方向用世界坐标表示，聚光灯内外半角以度数给出"""
        lamp = {"name": name, "type": kind, "color": color, "intensity": intensity}
        if reach is not None:
            lamp["range"] = reach
        if cone is not None:
            lamp["spot"] = {"innerConeAngle": math.radians(cone[0]), "outerConeAngle": math.radians(cone[1])}
        matrix = view_transform(position, direction if direction is not None else [0, 0, -1])
        self.node({"name": name, "matrix": matrix, "extensions": {"KHR_lights_punctual": {"light": len(self.lights)}}})
        self.lights.append(lamp)

    def camera(self, position, target, vertical_degrees):
        """记录开场镜头与环绕中心的距离，使拖动鼠标后仍然围绕龙巢观察"""
        direction = np.subtract(target, position)
        perspective = {"yfov": math.radians(vertical_degrees), "znear": 0.03}
        self.document["cameras"].append({"type": "perspective", "perspective": perspective})
        self.node({"name": "Opening view", "camera": 0, "matrix": view_transform(position, direction),
                   "extras": {"orbitDistance": float(np.linalg.norm(direction))}})

    def save(self):
        """写出可以直接拖入查看器的场景文件，并保存其引用的二进制几何数据"""
        self.document["buffers"] = [{"byteLength": len(self.binary), "uri": "eyrie.bin"}]
        (self.folder / "eyrie.bin").write_bytes(self.binary)
        (self.folder / "eyrie.gltf").write_text(json.dumps(self.document, indent=2), encoding="utf-8")


def unit(vector):
    """将非零方向缩放为单位长度，使它只描述朝向"""
    return np.asarray(vector) / np.linalg.norm(vector)


def view_transform(position, direction):
    """将镜头或灯的局部负 Z 轴转向目标方向，以 glTF 所需的逐列顺序写出变换矩阵"""
    backward = -unit(direction)
    up = [0, 1, 0] if abs(backward[1]) < 0.99 else [1, 0, 0]
    right = unit(np.cross(up, backward))
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack([right, np.cross(backward, right), backward])
    matrix[:3, 3] = position
    return matrix.T.ravel().tolist()


def grid_triangles(rows, columns):
    """沿网格行列顺序将每个四边形分成两个三角形，调用者按表面朝向排列行列"""
    corners = np.arange(rows * columns).reshape(rows, columns)
    first = corners[:-1, :-1].ravel()
    return np.concatenate([np.column_stack([first, first + columns, first + 1]),
                           np.column_stack([first + 1, first + columns, first + columns + 1])])


class MeshGroup:
    """合并小物体的几何，让同一丛枝条或晶体只需登记一次材质和网格"""

    def __init__(self):
        """为位置、纹理坐标和三角形索引分别建立连续的列表"""
        self.positions = []
        self.coordinates = []
        self.triangles = []

    def append(self, positions, triangles, coordinates=None):
        """把局部编号移动到当前列表末端，保留每个三角形的顶点顺序"""
        positions = np.asarray(positions)
        self.triangles.extend(np.asarray(triangles) + len(self.positions))
        self.positions.extend(positions)
        if coordinates is None:
            coordinates = positions[:, [0, 2]]
        self.coordinates.extend(coordinates)

    def submit(self, scene, name, material):
        """将同一组几何和纹理坐标生成一个可在查看器中找到的物体"""
        scene.mesh(name, material, self.positions, self.triangles, self.coordinates)


def tube(group, points, radii, sides=8):
    """沿一条折线建立逐渐变细的管状表面，用于交织的巢枝和蕨叶的主茎"""
    points = np.asarray(points)
    tangents = np.gradient(points, axis=0)
    reference = [0, 1, 0] if abs(unit(tangents[0])[1]) < 0.85 else [1, 0, 0]
    across = unit(np.cross(tangents[0], reference))
    angles = np.linspace(0, 2 * math.pi, sides + 1)
    rings = []
    for center, tangent, radius in zip(points, tangents, radii):
        forward = unit(tangent)
        across = unit(across - forward * np.dot(forward, across))
        second = np.cross(forward, across)
        rings.extend(center + radius * (np.outer(np.cos(angles), across) + np.outer(np.sin(angles), second)))
    group.append(rings, grid_triangles(len(points), sides + 1)[:, ::-1])

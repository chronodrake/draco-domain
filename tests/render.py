"""验证真实设备上的渲染、资源包、纹理和不同队列配置的输出"""

import argparse
import base64
import io
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def run(command, success=True):
    """记录程序输出并检查退出状态，失败时把驱动诊断交给 CTest"""
    result = subprocess.run([str(value) for value in command], capture_output=True, errors="replace", text=True)
    if (result.returncode == 0) != success:
        raise RuntimeError(f"Unexpected exit {result.returncode}\n{result.stdout}\n{result.stderr}")
    return result


def render(executable, directory, name, *options):
    """以固定种子和尺寸离屏渲染，返回读回的 RGB 像素与驱动报告"""
    image = directory / f"{name}.png"
    report = directory / f"{name}.json"
    run([executable, "--headless", "--validate", "--seed", 41, "--frames", 4, "--width", 160, "--height", 96,
         "--output", image, "--report", report, *options])
    metadata = json.loads(report.read_text(encoding="utf-8"))
    if metadata["validationErrors"] or len(metadata["frames"]) != 4:
        raise RuntimeError(f"Incomplete or invalid render: {name}")
    with Image.open(image) as picture:
        return np.asarray(picture.convert("RGB"), dtype=np.float64), metadata


def makeTexturedScene(path):
    """生成内嵌纹理的四边形，覆盖无索引网格、第二层场景节点以及外部光源数据"""
    positions = [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, -1, 0), (1, 1, 0), (-1, 1, 0)]
    coordinates = [(0, 1), (1, 1), (1, 0), (0, 1), (1, 0), (0, 0)]
    vertexData = b"".join(struct.pack("<3f", *point) for point in positions)
    textureData = b"".join(struct.pack("<2f", *point) for point in coordinates)
    binary = vertexData + textureData
    image = Image.new("RGB", (2, 2))
    image.putdata([(240, 10, 10), (10, 240, 10), (10, 10, 240), (220, 200, 10)])
    encoded = io.BytesIO()
    image.save(encoded, format="PNG")
    document = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 2]}],
        "nodes": [{"children": [1]}, {"mesh": 0, "name": "Textured quad"},
                  {"translation": [0, 0, 3], "extensions": {"KHR_lights_punctual": {"light": 0}}}],
        "extensionsUsed": ["KHR_lights_punctual"],
        "extensions": {"KHR_lights_punctual": {"lights": [{"type": "point", "intensity": 15.0}]}},
        "buffers": [{"byteLength": len(binary), "uri": "data:application/octet-stream;base64," + base64.b64encode(binary).decode()}],
        "bufferViews": [{"buffer": 0, "byteLength": len(vertexData)},
                        {"buffer": 0, "byteOffset": len(vertexData), "byteLength": len(textureData)}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 6, "type": "VEC3", "min": [-1, -1, 0], "max": [1, 1, 0]},
                      {"bufferView": 1, "componentType": 5126, "count": 6, "type": "VEC2"}],
        "images": [{"uri": "data:image/png;base64," + base64.b64encode(encoded.getvalue()).decode()}],
        "samplers": [{"magFilter": 9728}], "textures": [{"source": 0, "sampler": 0}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0}}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "material": 0}]}],
    }
    path.write_text(json.dumps(document), encoding="utf-8")


def checkPackage(executable, cooker, directory):
    """验证 glTF 的三个主色区域、打包前后的逐像素一致性和损坏资源包拒绝路径"""
    source = directory / "四色纹理.gltf"
    package = directory / "textured.drscene"
    makeTexturedScene(source)
    original, _ = render(executable, directory, "textured", "--scene", source)
    for channel in range(3):
        other = np.delete(original, channel, axis=2).max(axis=2)
        if np.count_nonzero(original[:, :, channel] > other + 40) < 40:
            raise RuntimeError("A primary texture color disappeared")
    model = executable.parent / "assets/models/demo.json"
    run([cooker, source, model, package])
    timestamp = package.stat().st_mtime_ns
    run([cooker, source, model, package])
    if package.stat().st_mtime_ns != timestamp:
        raise RuntimeError("An unchanged asset was rewritten")
    packed, _ = render(executable, directory, "packed", "--scene", package)
    if not np.array_equal(original, packed):
        raise RuntimeError("Asset packaging changed the image")
    with package.open("r+b") as stream:
        stream.seek(-1, 2)
        value = stream.read(1)[0]
        stream.seek(-1, 2)
        stream.write(bytes([value ^ 1]))
    run([executable, "--headless", "--scene", package, "--output", directory / "invalid.png"], success=False)


def checkComposedScene(executable, cooker, directory):
    """核对场景给定的开场镜头、天空纹理和柔光确实生效，并验证离线打包前后的逐像素结果"""
    source = directory / "composed.gltf"
    makeTexturedScene(source)
    original, _ = render(executable, directory, "ordinary-view", "--scene", source)
    document = json.loads(source.read_text(encoding="utf-8"))
    document["cameras"] = [{"type": "perspective", "perspective": {"yfov": 0.85, "znear": 0.01}}]
    document["scenes"][0]["nodes"].append(len(document["nodes"]))
    document["nodes"].append({"camera": 0, "translation": [0.2, 0.1, 4], "extras": {"orbitDistance": 4}})
    source.write_text(json.dumps(document), encoding="utf-8")
    opening, _ = render(executable, directory, "opening-view", "--scene", source)
    if np.mean(np.abs(original - opening)) < 2:
        raise RuntimeError("The authored camera did not change the opening view")
    document["scenes"][0]["extras"] = {"environmentTexture": 0, "bloom": True}
    source.write_text(json.dumps(document), encoding="utf-8")
    composed, report = render(executable, directory, "composed-view", "--scene", source)
    if np.mean(np.abs(opening[:8] - composed[:8])) < 8 or "Composite highlights" not in report["frames"][-1]["passesMs"]:
        raise RuntimeError("The authored environment or bloom pass is missing")
    package = directory / "composed.drscene"
    run([cooker, source, executable.parent / "assets/models/demo.json", package])
    packed, _ = render(executable, directory, "composed-package", "--scene", package)
    if not np.array_equal(composed, packed):
        raise RuntimeError("The package lost the opening camera, sky, or highlights")


def checkPaths(executable, directory):
    """比较相同场景下的光追、线程、队列和推理路径，静态参考图按像素误差容许驱动差异"""
    golden = Path(__file__).parent / "golden"
    for mode in ("raster", "hybrid", "path"):
        expected, report = render(executable, directory, mode, "--mode", mode, "--density", 0.8, "--samples", 2)
        serial, _ = render(executable, directory, mode + "-serial", "--mode", mode, "--density", 0.8,
                           "--samples", 2, "--single-queue", "--workers", 1)
        if not np.array_equal(expected, serial):
            raise RuntimeError(f"Queue or worker count changed {mode} output")
        with Image.open(golden / (report["mode"] + ".png")) as reference:
            difference = np.abs(expected - np.asarray(reference.convert("RGB")))
        if np.mean(difference) > 2.0:
            raise RuntimeError(f"{mode} reference error: {np.mean(difference)}")

    ordinary, _ = render(executable, directory, "ordinary", "--material", 0, "--density", 0)
    neural, _ = render(executable, directory, "neural", "--material", 1, "--density", 0)
    volume, _ = render(executable, directory, "volume", "--material", 1, "--density", 1)
    if np.max(np.abs(ordinary - neural)) < 5 or np.mean(np.abs(neural - volume)) < 0.1:
        raise RuntimeError("Neural material or volume has no visible effect")
    baked, _ = render(executable, directory, "baked", "--inference", "baked", "--density", 1)
    if np.mean(np.abs(volume - baked)) > 0.5:
        raise RuntimeError("Baked model diverges from per-pixel inference")


def checkMotion(executable, directory):
    """把运动物体与预先摆到同一位置的静态物体对照，三条路径都应看见相同的表面和阴影"""
    studio = executable.parent / "assets/scenes/studio.json"
    document = json.loads(studio.read_text(encoding="utf-8"))
    sphere = document["objects"][1]
    sphere["motion"] = {"frequency": 5, "travel": [0.75, 0, 0]}
    moving = directory / "moving.json"
    moving.write_text(json.dumps(document), encoding="utf-8")
    del sphere["motion"]
    sphere["center"][0] += 0.75
    fixed = directory / "fixed.json"
    fixed.write_text(json.dumps(document), encoding="utf-8")
    for mode in ("raster", "hybrid", "path"):
        # 第四帧对应模拟时间 3/60 秒，五赫兹正弦运动在此刻到达正向最大位移
        options = ["--no-temporal", "--mode", mode]
        animated, report = render(executable, directory, "motion-" + mode, "--scene", moving, *options)
        target = directory / ("static-" + mode + ".png")
        run([executable, "--headless", "--validate", "--scene", fixed, "--seed", 41,
             "--frames", 1, "--width", 160, "--height", 96, "--output", target, *options])
        with Image.open(target) as picture:
            error = np.abs(animated - np.asarray(picture.convert("RGB")))
        if error.mean() > 1.0:
            raise RuntimeError(f"Animated and fixed {mode} geometry differ by {error.mean()}")
        if report["mode"] != "raster" and "Update ray tracing instances" not in report["frames"][-1]["passesMs"]:
            raise RuntimeError("Missing top-level acceleration update")


def checkTransparency(executable, directory):
    """在纹理与背景保持一致时改变透明度，检查混合步骤确实改变了图像"""
    scene = directory / "glass.gltf"
    makeTexturedScene(scene)
    document = json.loads(scene.read_text(encoding="utf-8"))
    material = document["materials"][0]
    material["alphaMode"] = "BLEND"
    for mode in ("raster", "hybrid", "path"):
        captures = []
        for opacity in (0, 0.5, 1):
            material["pbrMetallicRoughness"]["baseColorFactor"] = [1, 1, 1, opacity]
            scene.write_text(json.dumps(document), encoding="utf-8")
            image, report = render(executable, directory, f"glass-{mode}-{opacity}", "--scene", scene, "--mode", mode)
            captures.append(image)
            if "Composite transparency" not in report["frames"][-1]["passesMs"]:
                raise RuntimeError("Missing transparency composition")
        for first, second in zip(captures, captures[1:]):
            if np.mean(np.abs(first - second)) < 1:
                raise RuntimeError(f"Transparency failed to affect the {mode} image")


def checkMask(executable, directory):
    """分别以三条路径绘制镂空纹理，检查阈值两侧的像素是否落到背景或保留表面"""
    scene = directory / "leaves.gltf"
    makeTexturedScene(scene)
    document = json.loads(scene.read_text(encoding="utf-8"))
    material = document["materials"][0]
    material["alphaMode"] = "MASK"
    material["alphaCutoff"] = 0.5
    material["emissiveFactor"] = [0.5, 0.5, 0.5]
    for mode in ("raster", "hybrid", "path"):
        images = []
        for opacity in (0.4, 0.6):
            material["pbrMetallicRoughness"]["baseColorFactor"] = [1, 1, 1, opacity]
            scene.write_text(json.dumps(document), encoding="utf-8")
            image, _ = render(executable, directory, f"leaves-{mode}-{opacity}", "--scene", scene, "--mode", mode)
            images.append(image)
        if np.mean(np.abs(images[0] - images[1])) < 5:
            raise RuntimeError(f"Alpha mask failed in {mode}")


def main():
    """为图像和实验报告建立独立的临时目录，依次检查 GPU 路径和资产往返"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("cooker", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        checkPaths(args.executable.resolve(), directory)
        checkPackage(args.executable.resolve(), args.cooker.resolve(), directory)
        checkComposedScene(args.executable.resolve(), args.cooker.resolve(), directory)
        checkMotion(args.executable.resolve(), directory)
        checkTransparency(args.executable.resolve(), directory)
        checkMask(args.executable.resolve(), directory)


if __name__ == "__main__":
    main()

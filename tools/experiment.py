"""按实验文件展开参数组合，运行离屏渲染并记录图像、耗时与可复现信息"""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import subprocess

import numpy as np
from PIL import Image


def fileHash(path):
    """根据文件的完整字节计算 SHA-256，供后续核对场景、模型、程序和输出图像"""
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        while block := stream.read(1024 * 1024):
            digest.update(block)
        return digest.hexdigest()


def imageMetrics(imagePath, referencePath):
    """对相同尺寸的 RGB 图像计算平均绝对误差、峰值信噪比和局部窗口结构相似性"""
    with Image.open(imagePath) as image, Image.open(referencePath) as reference:
        current = np.asarray(image.convert("RGB"), dtype=np.float64) / 255
        expected = np.asarray(reference.convert("RGB"), dtype=np.float64) / 255
    if current.shape != expected.shape:
        raise ValueError("Reference and capture dimensions differ")
    difference = current - expected
    squaredError = float(np.mean(difference ** 2))

    # 每个窗口按通道计算亮度、对比度和相关性，边沿的小窗口也参与统计
    similarities = []
    height, width = current.shape[:2]
    for top in range(0, height, 8):
        for left in range(0, width, 8):
            sample = current[top:top + 8, left:left + 8]
            target = expected[top:top + 8, left:left + 8]
            meanSample = sample.mean(axis=(0, 1))
            meanTarget = target.mean(axis=(0, 1))
            centeredSample = sample - meanSample
            centeredTarget = target - meanTarget
            covariance = (centeredSample * centeredTarget).mean(axis=(0, 1))
            variance = (centeredSample ** 2 + centeredTarget ** 2).mean(axis=(0, 1))
            luminance = (2 * meanSample * meanTarget + 0.01 ** 2) / (meanSample ** 2 + meanTarget ** 2 + 0.01 ** 2)
            structure = (2 * covariance + 0.03 ** 2) / (variance + 0.03 ** 2)
            similarities.append(float((luminance * structure).mean()))
    return {"meanAbsoluteError": float(np.abs(difference).mean()),
            "psnrDb": None if squaredError == 0 else -10 * math.log10(squaredError),
            "identicalPixels": squaredError == 0,
            "meanBlockSsim": statistics.mean(similarities)}


def runCase(executable, directory, parameters, scene, model, reference):
    """为一个参数组合创建独立输出目录，成功渲染后汇总逐步骤的显卡耗时"""
    directory.mkdir()
    image = directory / "image.png"
    timings = directory / "timings.json"
    command = [str(executable), "--headless", "--validate", "--scene", str(scene), "--model", str(model),
               "--output", str(image), "--report", str(timings), "--graph", str(directory / "graph.dot")]
    for name, value in parameters.items():
        if isinstance(value, bool):
            if value:
                command.append("--" + name)
        else:
            command.extend(["--" + name, str(value)])
    subprocess.run(command, check=True)
    report = json.loads(timings.read_text(encoding="utf-8"))
    sums = [sum(frame["passesMs"].values()) for frame in report["frames"]]
    result = {"directory": directory.name, "parameters": parameters, "actualMode": report["mode"],
              "gpu": report["gpu"], "imageSha256": fileHash(image),
              "medianWallMs": statistics.median(frame["wallMs"] for frame in report["frames"]),
              "actualInference": report["inference"], "inferenceFallback": report["inferenceFallback"],
              "medianSumOfPassTimesMs": statistics.median(sums), "validationErrors": report["validationErrors"]}
    if reference:
        result["comparison"] = imageMetrics(image, reference)
    return result


def main():
    """解析实验文件，相对路径以实验文件所在目录为准，输出目录须为新的目录"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    experiment = json.loads(args.experiment.read_text(encoding="utf-8"))
    base = args.experiment.resolve().parent
    scene = (base / experiment["scene"]).resolve()
    model = (base / experiment["model"]).resolve()
    reference = base / experiment["reference"] if experiment.get("reference") else None
    executable = args.executable.resolve()

    choices = experiment.get("scan", {})
    if any(not isinstance(values, list) or not values for values in choices.values()):
        parser.error("Every scan parameter needs a nonempty array")
    summary = {"sceneSha256": fileHash(scene), "modelSha256": fileHash(model),
               "executableSha256": fileHash(executable), "experimentSha256": fileHash(args.experiment), "runs": []}
    summary["onnxSha256"] = {}
    for network in ("material", "volume"):
        path = model.with_suffix(f".{network}.onnx")
        if path.is_file():
            summary["onnxSha256"][network] = fileHash(path)
    args.output.mkdir(parents=True)
    for index, combination in enumerate(itertools.product(*choices.values()), start=1):
        parameters = {**experiment.get("parameters", {}), **dict(zip(choices, combination, strict=True))}
        directory = args.output / f"run-{index:03d}"
        summary["runs"].append(runCase(executable, directory, parameters, scene, model, reference))
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

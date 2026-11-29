"""训练两个供示例场景使用的小型网络并导出运行时权重"""

import argparse
import json
from pathlib import Path

import torch
from torch import nn


def materialTarget(features):
    """根据三个局部表面特征生成演示用的颜色和粗糙度训练目标"""
    horizontal, vertical, depth = features.unbind(dim=1)
    band = torch.sigmoid(3.4 * horizontal - 2.1 * vertical + depth)
    return torch.stack((0.20 + 0.68 * band, 0.42 + 0.50 * band,
                        0.85 - 0.45 * band, 0.16 + 0.42 * band), dim=1)


def volumeTarget(features):
    """用空间位置生成一团偏暖的介质，第四个输出分量描述局部密度"""
    horizontal, vertical, depth = features.unbind(dim=1)
    density = torch.sigmoid(2.7 - 2.4 * (horizontal.abs() + vertical.abs() + depth.abs()))
    return torch.stack((0.65 + 0.28 * density, 0.55 + 0.17 * density,
                        0.60 - 0.25 * density, density), dim=1)


def trainNetwork(target, extent, steps, generator):
    """用独立均匀样本拟合目标函数，并在另一批样本上测量均方根误差"""
    model = nn.Sequential(nn.Linear(3, 8), nn.ReLU(), nn.Linear(8, 4), nn.Sigmoid())
    optimizer = torch.optim.Adam(model.parameters(), lr=0.012)
    for step in range(steps):
        inputs = (torch.rand(512, 3, generator=generator) * 2 - 1) * extent
        difference = model(inputs) - target(inputs)
        optimizer.zero_grad()
        difference.square().mean().backward()
        optimizer.step()

    with torch.no_grad():
        validation = (torch.rand(4096, 3, generator=generator) * 2 - 1) * extent
        error = (model(validation) - target(validation)).square().mean().sqrt().item()
    return model.eval(), error


def exportWeights(model):
    """按输出单元依次保存输入权重和偏置，顺序与显卡中的前向计算一致"""
    weights = []
    for layer in (model[0], model[2]):
        for row, bias in zip(layer.weight.detach(), layer.bias.detach(), strict=True):
            weights.extend(row.tolist())
            weights.append(bias.item())
    return weights


def main():
    """从固定种子训练材质和体积网络，将权重和验证误差写入一个模型文件"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    result = {"version": 1, "layers": [3, 8, 4], "training": {
        "seed": args.seed, "steps": args.steps, "samplesPerBatch": 512, "validationSamples": 4096,
        "torch": torch.__version__, "validationRmse": {},
    }}
    for name, target, extent in (("material", materialTarget, 1), ("volume", volumeTarget, 2)):
        model, error = trainNetwork(target, extent, args.steps, generator)
        result[name] = exportWeights(model)
        result["training"]["validationRmse"][name] = error

    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["training"]["validationRmse"]))


if __name__ == "__main__":
    main()

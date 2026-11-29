"""生成固定布局的中型场景或绘制调用压力场景"""

import argparse
import json
import math
from pathlib import Path


def makeScene(objects, spheres, lights):
    """将球体和长方体排列在规则网格上，有限范围的点光源均匀覆盖场景"""
    columns = math.ceil(math.sqrt(objects))
    entries = []
    for index in range(objects):
        column, row = index % columns, index // columns
        center = [(column - columns / 2) * 1.25, 0, (row - columns / 2) * 1.25]
        if index < spheres:
            entries.append({"type": "sphere", "radius": 0.5, "center": center, "material": index % 2})
        else:
            entries.append({"type": "box", "extent": [0.44, 0.4, 0.44], "center": center, "material": index % 2})

    sources = []
    side = math.ceil(math.sqrt(lights))
    spacing = columns * 1.25 / side
    for index in range(lights):
        x = (index % side + 0.5 - side / 2) * spacing
        z = (index // side + 0.5 - side / 2) * spacing
        sources.append({"position": [x, 3, z], "range": max(6, spacing * 1.8), "power": [32, 38, 42]})
    return {"materials": [{"color": [0.14, 0.47, 0.51], "metal": 0.45, "rough": 0.33},
                          {"color": [0.72, 0.35, 0.14], "metal": 0.14, "rough": 0.5}],
            "objects": entries, "lights": sources}


def main():
    """写入可直接加载或打包的场景文件，draws 档使用一万个各含一个网格块的物体"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", choices=["medium", "draws", "large"], default="medium")
    args = parser.parse_args()
    sizes = {"medium": (5000, 500, 256), "draws": (10000, 0, 1), "large": (20000, 2500, 1024)}
    args.output.write_text(json.dumps(makeScene(*sizes[args.profile]), separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()

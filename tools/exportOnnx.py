"""把工程的两组全连接网络权重导出为可批量求值的 ONNX 模型"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def exportNetwork(weights, destination):
    """将每个单元的权重和偏置拆开，构造两层矩阵乘法和激活函数"""
    if len(weights) != 68:
        raise ValueError("A 3-8-4 network needs 68 parameters")
    first = np.asarray(weights[:32], dtype=np.float32).reshape(8, 4)
    second = np.asarray(weights[32:], dtype=np.float32).reshape(4, 9)
    initializers = [numpy_helper.from_array(first[:, :3].T.copy(), "inputWeights"),
                    numpy_helper.from_array(first[:, 3].copy(), "inputBias"),
                    numpy_helper.from_array(second[:, :8].T.copy(), "outputWeights"),
                    numpy_helper.from_array(second[:, 8].copy(), "outputBias")]
    nodes = [helper.make_node("Gemm", ["features", "inputWeights", "inputBias"], ["hiddenInput"]),
             helper.make_node("Relu", ["hiddenInput"], ["hidden"]),
             helper.make_node("Gemm", ["hidden", "outputWeights", "outputBias"], ["outputInput"]),
             helper.make_node("Sigmoid", ["outputInput"], ["appearance"])]
    graph = helper.make_graph(nodes, "Appearance",
                              [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["samples", 3])],
                              [helper.make_tensor_value_info("appearance", TensorProto.FLOAT, ["samples", 4])],
                              initializers)
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, destination)


def main():
    """在权重文件旁边生成材质和体积模型，两个文件名与渲染器的加载约定一致"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    source = json.loads(args.model.read_text(encoding="utf-8"))
    for name in ("material", "volume"):
        exportNetwork(source[name], args.model.with_suffix(f".{name}.onnx"))


if __name__ == "__main__":
    main()

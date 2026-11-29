#pragma once
#include "data/scene.hpp"
#include <array>
#include <span>

namespace dragon {
// 每个样本由三个输入特征得到四个输出值，样本按连续行存放
struct Tensor {
	size_t rows, columns;
	std::vector<float> values;
};
struct InferenceResult {
	std::string backend;
	std::string fallback;
};

// 生成三维规则网格的输入特征，材质取值范围为正负一，体积取值范围为正负二
Tensor makeFeatures(float extent);

// 根据所选后端准备着色器的权重或查找表，返回实际采用的后端及回退原因
InferenceResult prepareInference(Scene &scene, const std::filesystem::path &model, const std::string &requested);

// 将整批输入送入指定的 ONNX 模型，返回每个输入特征对应的四个输出值
Tensor runOnnx(const std::filesystem::path &model, const Tensor &features, bool directMl);
} // namespace dragon

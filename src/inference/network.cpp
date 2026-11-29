#include "network.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace dragon {
namespace {
constexpr int gridSize = 32;
constexpr int networkSize = 68;

// 对一批特征执行两层全连接运算，每行独立产生颜色和一个材质或密度分量
Tensor runCpu(const Tensor &features, std::span<const float> weights)
{
	Tensor output{features.rows, 4};
	output.values.reserve(features.rows * 4);
	for (size_t row = 0; row < features.rows; ++row) {
		std::array<float, 8> hidden{};
		for (size_t unit = 0; unit < hidden.size(); ++unit) {
			size_t start = unit * 4;
			float weighted = weights[start + 3];
			for (size_t input = 0; input < 3; ++input)
				weighted += features.values[row * 3 + input] * weights[start + input];
			hidden[unit] = std::max(weighted, 0.f);
		}
		for (size_t channel = 0; channel < 4; ++channel) {
			size_t start = 32 + channel * 9;
			float weighted = weights[start + 8];
			for (size_t unit = 0; unit < hidden.size(); ++unit)
				weighted += hidden[unit] * weights[start + unit];
			output.values.push_back(1.f / (1.f + std::exp(-std::clamp(weighted, -32.f, 32.f))));
		}
	}
	return output;
}

// 两个网络都成功求值后再一起追加到场景，避免加载失败时留下部分查找表
std::vector<float> buildTables(const Scene &scene, const std::filesystem::path &model, const std::string &backend)
{
	std::vector<float> tables;
	for (int index = 0; index < 2; ++index) {
		Tensor features = makeFeatures(index == 0 ? 1.f : 2.f);
		Tensor result;
		if (backend == "baked") {
			result = runCpu(features, std::span(scene.weights).subspan(index * networkSize, networkSize));
		}
		else {
			auto path = model;
			path.replace_extension(index == 0 ? ".material.onnx" : ".volume.onnx");
			result = runOnnx(path, features, backend == "directml");
		}
		if (result.columns != 4 || result.rows != features.rows || result.values.size() != features.rows * 4)
			throw std::runtime_error("Model output must have four values per sample");
		for (float value : result.values)
			if (!std::isfinite(value))
				throw std::runtime_error("Model produced a non-finite output");
		tables.insert(tables.end(), result.values.begin(), result.values.end());
	}
	return tables;
}
} // namespace

// 按横向、纵向、深度依次递增的顺序生成样本，着色器查找表沿相同顺序寻址
Tensor makeFeatures(float extent)
{
	Tensor features{gridSize * gridSize * gridSize, 3};
	features.values.reserve(features.rows * 3);
	for (int depth = 0; depth < gridSize; ++depth) {
		for (int row = 0; row < gridSize; ++row) {
			for (int column = 0; column < gridSize; ++column) {
				for (auto coordinate : {column, row, depth})
					features.values.push_back((2.f * coordinate / (gridSize - 1) - 1.f) * extent);
			}
		}
	}
	return features;
}

// 保留逐像素网络，或把模型提前求值为三维查找表，外部后端不可用时用已加载的权重生成同布局的表
InferenceResult prepareInference(Scene &scene, const std::filesystem::path &model, const std::string &requested)
{
	if (requested == "shader" || requested == "cuda" || requested == "cuda-staging")
		return {requested, {}};
	if (requested != "baked" && requested != "onnx-cpu" && requested != "directml")
		throw std::invalid_argument("Unknown inference backend: " + requested);

	InferenceResult result{requested, {}};
	std::vector<float> tables;
	try {
		tables = buildTables(scene, model, requested);
	}
	catch (const std::exception &error) {
		if (requested == "baked")
			throw;
		result = {"baked", error.what()};
		tables = buildTables(scene, model, result.backend);
	}
	scene.weights.resize(2 * networkSize);
	scene.weights.insert(scene.weights.end(), tables.begin(), tables.end());
	return result;
}
} // namespace dragon

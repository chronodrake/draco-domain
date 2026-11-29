#include "application.hpp"
#include <SDL3/SDL.h>
#include <charconv>
#include <iostream>

namespace dragon {
// 显示窗口操作方式和离屏实验可用的参数
void showHelp()
{
	std::cout << "dragon [--headless] [--mode raster|hybrid|path] [--scene FILE] [--model FILE]\n"
				 "       [--draw-batch N] [--full-detail] [--single-queue] [--workers N] [--width N] [--height N] [--frames N] [--samples N] [--seed N]\n"
				 "       [--inference shader|baked|directml|onnx-cpu|cuda|cuda-staging] [--exposure X] [--material X] [--density X] [--no-temporal] [--validate]\n"
				 "       [--preview RESOURCE] [--output IMAGE.png] [--report PROFILE.json] [--graph GRAPH.dot]\n"
				 "Viewer: drag to orbit, wheel to zoom, Home restores opening view, F1 toggles controls (--hide-panel starts with controls hidden), 1/2/3 choose rendering mode, N switches debug view, F5 reloads, Esc exits\n";
}

// 从命令行参数解析一个完整数字，并检查它是否位于当前选项允许的范围内
template <typename Value>
Value readNumber(const std::string &text, Value minimum, Value maximum)
{
	Value value{};
	auto result = std::from_chars(text.data(), text.data() + text.size(), value);
	if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || !(value >= minimum && value <= maximum))
		throw std::invalid_argument("Invalid numeric value: " + text);
	return value;
}

// 按参数说明解析取值，窗口滑块和命令行使用同一组范围
bool readParameter(Parameters &parameters, const std::string &option, const std::string &value)
{
	for (const ParameterSpec &spec : parameterSpecs) {
		if (spec.option == option) {
			parameters.*spec.member = readNumber(value, spec.minimum, spec.maximum);
			return true;
		}
	}
	return false;
}

// 把用户输入的渲染模式名称转换成技术层的枚举值
Mode readMode(const std::string &name)
{
	if (name == "raster")
		return Mode::raster;
	if (name == "hybrid")
		return Mode::hybrid;
	if (name == "path")
		return Mode::path;
	throw std::invalid_argument("Unknown rendering mode: " + name);
}

// 解析场景、输出路径和实验参数，默认资源随可执行文件一起部署
Options readOptions(int count, wchar_t **arguments)
{
	Options options;
#ifndef NDEBUG
	options.validate = true;
#endif
	const auto root = std::filesystem::u8path(SDL_GetBasePath());
	options.scene = root / "assets/scenes/studio.json";
	options.model = root / "assets/models/demo.json";
	options.programs = root / "programs";
	for (int index = 1; index < count; ++index) {
		std::string option = std::filesystem::path(arguments[index]).string();
		if (option == "--hide-panel") {
			options.hidePanel = true;
			continue;
		}
		if (option == "--full-detail") {
			options.fullDetail = true;
			continue;
		}
		if (option == "--single-queue") {
			options.asyncCompute = false;
			continue;
		}
		if (option == "--headless") {
			options.headless = true;
			continue;
		}
		if (option == "--validate") {
			options.validate = true;
			continue;
		}
		if (option == "--no-temporal") {
			options.temporal = false;
			continue;
		}
		if (index + 1 == count)
			throw std::invalid_argument("Missing value for " + option);
		auto path = std::filesystem::path(arguments[++index]);
		auto utf8 = path.u8string();
		std::string value(utf8.begin(), utf8.end());
		if (option == "--scene")
			options.scene = path;
		else if (option == "--inference")
			options.inference = value;
		else if (option == "--preview")
			options.preview = value;
		else if (option == "--model")
			options.model = path;
		else if (option == "--output")
			options.output = path;
		else if (option == "--report")
			options.report = path;
		else if (option == "--graph")
			options.graph = path;
		else if (option == "--mode")
			options.mode = readMode(value);
		else if (option == "--draw-batch")
			options.drawBatch = readNumber(value, 1u, UINT32_MAX);
		else if (option == "--workers")
			options.workers = readNumber(value, 1u, 32u);
		else if (option == "--width")
			options.size.width = readNumber(value, 1u, 16384u);
		else if (option == "--height")
			options.size.height = readNumber(value, 1u, 16384u);
		else if (option == "--frames")
			options.frames = readNumber(value, 1u, 10000000u);
		else if (option == "--samples")
			options.samples = readNumber(value, 1u, 256u);
		else if (option == "--seed")
			options.seed = readNumber(value, 0u, UINT32_MAX);
		else if (!readParameter(options.parameters, option, value))
			throw std::invalid_argument("Unknown option: " + option);
	}
	if (options.headless && !options.frames)
		options.frames = 1;
	if (options.headless && options.output.empty())
		options.output = "capture.png";
	return options;
}

} // namespace dragon

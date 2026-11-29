#include "application.hpp"
#include "inference/network.hpp"

#include <SDL3/SDL.h>
#include <chrono>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

namespace dragon {
namespace {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

// 将 PNG 编码器每次生成的一段压缩数据追加到输出文件
void writePixels(void *context, void *bytes, int size)
{
	static_cast<std::ostream *>(context)->write(static_cast<const char *>(bytes), size);
}

// 用文件系统的原生路径打开文件，以便场景目录和图像名称使用中文
void saveImage(const std::filesystem::path &path, Extent size, const std::vector<uint8_t> &pixels)
{
	std::ofstream file(path, std::ios::binary);
	if (!file || pixels.size() != size_t(size.width) * size.height * 4)
		throw std::runtime_error("Cannot open image or pixel count does not match the frame size");

	int written = stbi_write_png_to_func(writePixels, &file, size.width, size.height, 4, pixels.data(), int(size.width * 4));
	if (!written || !file.flush())
		throw std::runtime_error("Cannot finish writing the PNG image");
}

// 将 Windows 原生文件名转换为报告使用的 UTF-8 编码，保留中文场景和模型名称
std::string reportPath(const std::filesystem::path &path)
{
	auto text = path.generic_u8string();
	return {text.begin(), text.end()};
}

// 写出实验报告或帧图依赖关系，并在数据无法完整写入磁盘时返回错误
void saveText(const std::filesystem::path &path, const std::string &text)
{
	std::ofstream file(path, std::ios::binary);
	if (!(file << text).flush())
		throw std::runtime_error("Cannot write the requested report or frame graph");
}

// 优先使用所选渲染方式，设备缺少完整光追管线时优先尝试计算着色器里的光线查询
Mode supportedMode(Mode requested, const DeviceFeatures &features)
{
	if (requested == Mode::path && !features.trace)
		requested = Mode::hybrid;
	if (requested == Mode::hybrid && !features.query)
		requested = Mode::raster;
	return requested;
}

// 为实验报告返回与命令行选项一致的渲染模式名称
const char *modeName(Mode mode)
{
	switch (mode) {
		case Mode::path:
			return "path";
		case Mode::hybrid:
			return "hybrid";
		default:
			return "raster";
	}
}

// 只有步骤组合或图像尺寸变化时才重新创建图像和管线
bool needsNewPlan(const View &current, const View &previous)
{
	bool usesVolume = current.parameters.volumeDensity > 0;
	bool usedVolume = previous.parameters.volumeDensity > 0;
	return current.preview != previous.preview || current.size != previous.size || current.mode != previous.mode ||
		   current.temporal != previous.temporal || usesVolume != usedVolume;
}

// 把最终采用的步骤和资源名称交给查看器，帧图文件也使用同一份执行计划
void publishPlan(const Plan &plan, const Options &options, WindowState *panel)
{
	if (!options.graph.empty())
		saveText(options.graph, plan.dot());
	if (!panel)
		return;

	std::lock_guard lock(panel->mutex);
	panel->passes.clear();
	panel->resources.clear();
	panel->textures.clear();
	for (const Step &step : plan.steps)
		panel->passes.push_back(plan.passes[step.pass].name);
	for (const Resource &resource : plan.resources) {
		panel->resources.push_back(resource.name);
		if (resource.kind == Kind::texture && resource.name != "viewer preview")
			panel->textures.push_back(resource.name);
	}
}

// 根据场景和视角编排当前渲染步骤，CUDA 初始化失败时改用中央处理器预计算的查找表
void preparePlan(Device &device, Scene &scene, const Options &options, const View &view,
				 Extent size, InferenceResult &inference, WindowState *panel)
{
	Settings settings{view.mode, view.parameters.volumeDensity > 0, view.temporal, inference.backend, view.preview};
	auto recipe = compose(scene, size, settings, panel != nullptr);
	try {
		// 设备接管执行计划前保留一份供查看器或文件输出使用的描述
		device.prepare(recipe.plan, recipe.upload);
	}
	catch (const ExternalComputeError &error) {
		inference = prepareInference(scene, options.model, "baked");
		inference.fallback = error.what();
		std::cerr << "CUDA fallback to baked: " << error.what() << '\n';
		settings.inference = inference.backend;
		recipe = compose(scene, size, settings, panel != nullptr);
		device.prepare(recipe.plan, recipe.upload);
	}
	publishPlan(recipe.plan, options, panel);
}

// 先在临时场景中完成文件读取和模型准备，加载失败时将原因留在面板中，继续显示此前的场景
bool loadDroppedAssets(Scene &scene, InferenceResult &inference, Options &active, const View &view, WindowState &panel)
{
	try {
		Scene next = loadScene(view.scenePath, view.modelPath);
		auto nextInference = prepareInference(next, view.modelPath, active.inference);
		scene = std::move(next);
		inference = std::move(nextInference);
		active.scene = view.scenePath;
		active.model = view.modelPath;
		std::lock_guard lock(panel.mutex);
		panel.assetMessage = inference.fallback;
		return true;
	}
	catch (const std::exception &error) {
		std::lock_guard lock(panel.mutex);
		panel.assetMessage = std::string("Load failed: ") + error.what();
		return false;
	}
}

// 保存最近一次成功渲染的相机投影，使新视角能够找到同一表面在上一帧中的位置
struct FrameHistory {
	unsigned count = 0;
	Frame frame{};
	View view{};
};

// 整理着色器本帧读取的输入，当表面着色设置改变时重新开始跨帧累积
Frame makeFrame(const Scene &scene, const Options &options, const View &view, Extent size, FrameHistory &history)
{
	bool moved = view.yaw != history.view.yaw || view.pitch != history.view.pitch || view.zoom != history.view.zoom;
	if (view.parameters != history.view.parameters || view.debug != history.view.debug ||
		(view.mode == Mode::path && moved))
		history.count = 0;

	Frame frame = camera(scene, size.width, size.height, view.yaw, view.pitch, view.zoom);
	if (view.temporal && view.mode != Mode::path)
		jitterCamera(frame, history.count);
	frame.previousProjection = history.frame.viewProjection;
	frame.previousEye = history.frame.eye;
	frame.cameraMoved = moved;
	frame.fullDetail = options.fullDetail;
	frame.frameIndex = history.count;
	frame.seed = options.seed;
	frame.sampleCount = options.samples;
	frame.parameters = view.parameters;
	frame.debugView = view.debug;
	return frame;
}

// 保存每个步骤的显卡时间，以及本帧从提交工作到结果可读取的实际耗时
void recordTimes(Json &report, unsigned index, double wallMs, const Result &result)
{
	Json timings = Json::object();
	for (const auto &sample : result.times)
		timings[sample.pass] = sample.milliseconds;
	report["frames"].push_back({
		{"index", index},
		{"wallMs", wallMs},
		{"workerRecordMs", result.recordMs},
		{"workerMergeMs", result.mergeMs},
		{"passesMs", std::move(timings)},
	});
}

// 发布场景信息供窗口显示，较大的对象名称列表只在加载场景时复制一次
void publishScene(WindowState &panel, const Scene &scene, const DeviceFeatures &features)
{
	std::lock_guard lock(panel.mutex);
	panel.gpu = features.gpu;
	panel.objects = scene.names;
	panel.triangles = unsigned(scene.fullTriangles);
	panel.clusters = unsigned(scene.clusters.size());
}
} // namespace

// 驱动窗口和离屏实验共用的逐帧循环，渲染线程独占设备，主线程只发布用户调整后的参数
void runRenderer(const Options &options, SDL_Window *window, WindowState &shared)
{
	Device device(window, options.validate, options.programs, options.workers, window ? &shared.overlay : nullptr,
				  options.asyncCompute, options.drawBatch);
	Scene scene = loadScene(options.scene, options.model);
	auto inference = prepareInference(scene, options.model, options.inference);
	const auto &features = device.features();
	std::cout << "GPU: " << features.gpu << "\nScene: " << scene.fullTriangles << " triangles, "
			  << scene.clusters.size() << " meshlets\n";
	if (!inference.fallback.empty())
		std::cerr << "Inference fallback to " << inference.backend << ": " << inference.fallback << '\n';
	if (window)
		publishScene(shared, scene, features);

	Json report = {
		{"gpu", features.gpu},
		{"seed", options.seed},
		{"samples", options.samples},
		{"workers", options.workers},
		{"asyncCompute", features.asyncCompute},
		{"requestedMode", modeName(options.mode)},
		{"requestedInference", options.inference},
	};
	Options active = options;
	unsigned assetRevision = 0;
	FrameHistory history;
	Extent size{};
	unsigned frameIndex = 0;
	bool rebuild = true;
	while (!shared.stop) {
		View view = shared.snapshots.read();
		if (!view.size.width || !view.size.height) {
			SDL_Delay(12);
			continue;
		}
		view.mode = supportedMode(view.mode, features);
		bool assetsChanged = false;
		if (view.assetRevision != assetRevision) {
			assetRevision = view.assetRevision;
			assetsChanged = loadDroppedAssets(scene, inference, active, view, shared);
			if (assetsChanged)
				publishScene(shared, scene, features);
		}
		if (rebuild || assetsChanged || needsNewPlan(view, history.view)) {
			if (rebuild || view.size != history.view.size)
				size = device.resize(view.size);
			preparePlan(device, scene, active, view, size, inference, window ? &shared : nullptr);
			history.count = 0;
		}

		if (!scene.motions.empty()) {
			animate(scene, double(frameIndex) / 60.);
			device.updateInstances(scene.transforms);
			history.count = 0;
		}
		Frame frame = makeFrame(scene, options, view, size, history);
		bool last = options.frames && frameIndex + 1 == options.frames;
		bool capture = last && !options.output.empty();
		auto start = Clock::now();
		auto result = device.render(std::as_bytes(std::span(&frame, 1)), capture);
		double wallMs = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
		rebuild = result.resized;
		if (result.resized && result.times.empty() && result.rgba.empty())
			continue;

		if (window) {
			std::lock_guard lock(shared.mutex);
			shared.times = result.times;
		}
		if (capture) {
			saveImage(options.output, size, result.rgba);
			if (view.mode != Mode::path) {
				report["drawnOpaqueTriangles"] = result.drawnTriangles;
				report["drawnOpaqueMeshlets"] = result.drawnClusters;
			}
		}
		if (!options.report.empty())
			recordTimes(report, frameIndex, wallMs, result);
		if (!options.report.empty() && (frameIndex % 600 == 0 || last)) {
			report["memorySamples"].push_back({{"frame", frameIndex}, {"allocatedBytes", device.allocatedBytes()}});
		}
		history.frame = frame;
		history.view = view;
		++history.count;
		++frameIndex;
		if (last)
			break;
	}

	if (!options.report.empty()) {
		report["triangles"] = scene.fullTriangles;
		report["animatedObjects"] = scene.motions.size();
		report["objects"] = scene.meshes.size();
		report["meshlets"] = scene.clusters.size();
		report["lights"] = scene.lights.size();
		report["allocatedBytes"] = device.allocatedBytes();
		report["transferQueue"] = features.transferQueue;
		report["modelVersion"] = 1;
		report["inferencePrecision"] = "float32";
		report["fullDetail"] = options.fullDetail;
		report["validationEnabled"] = options.validate;
		report["sceneFile"] = reportPath(active.scene);
		report["modelFile"] = reportPath(active.model);
		for (const ParameterSpec &spec : parameterSpecs)
			report["parameters"][std::string(spec.option)] = history.view.parameters.*spec.member;
		report["width"] = size.width;
		report["height"] = size.height;
		report["validationErrors"] = device.errors();
		report["mode"] = modeName(history.view.mode);
		report["inference"] = features.externalBackend.empty() ? inference.backend : features.externalBackend;
		report["inferenceFallback"] = inference.fallback;
		saveText(options.report, report.dump(2));
	}
	if (device.errors())
		throw std::runtime_error("Vulkan validation reported errors");
}

} // namespace dragon

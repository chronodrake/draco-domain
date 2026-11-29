#pragma once
#include "graph.hpp"
#include "overlay.hpp"
#include <filesystem>
#include <map>
#include <glm/mat4x4.hpp>
#include <memory>
#include <span>
#include <stdexcept>
struct SDL_Window;
namespace dragon {

// 图像的像素宽度和高度
struct Extent {
	uint32_t width, height;

	// 比较两张图像的像素尺寸，供窗口变化时判断是否需要重建资源
	bool operator==(const Extent &) const = default;
};
struct DeviceFeatures {
	std::string gpu, externalBackend;
	bool query = false, trace = false, asyncCompute = false, transferQueue = false;
};
struct Geometry {
	uint32_t first, count, stride;
	bool visibleToRays = true, alphaTest = false;
};
// 描述一次外部计算，内核从缓冲开头读取输入，并在预留空间中写入输出
class ExternalComputeError : public std::runtime_error {
  public:
	using std::runtime_error::runtime_error;
};

struct ExternalKernel {
	std::string buffer, program, entry;
	size_t bytes = 0;
	unsigned items = 0;
	bool staging = false;
};

struct Upload {
	bool movingInstances = false;
	ExternalKernel external;
	std::map<std::string, std::span<const std::byte>> buffers;
	std::vector<Geometry> geometry;
	std::string positions;
};
struct Sample {
	std::string pass;
	double milliseconds;
};
struct Result {
	std::vector<uint8_t> rgba;
	std::vector<Sample> times;
	bool resized = false;
	uint64_t drawnTriangles = 0;
	unsigned drawnClusters = 0;
	double recordMs = 0, mergeMs = 0;
};
class Device {
  public:
	// 连接图形设备，window 为空时使用离屏渲染，validate 用于启用接口使用检查
	Device(SDL_Window *window, bool validate, const std::filesystem::path &shaderDirectory, unsigned workers = 1, OverlayState *overlay = nullptr, bool asyncCompute = true, unsigned drawBatch = UINT32_MAX);

	// 等待已提交的工作结束，按依赖顺序释放设备和图像资源
	~Device();

	// 读取当前显卡名称以及它支持的光线查询和路径追踪能力
	const DeviceFeatures &features() const;

	// 根据窗口和设备允许的尺寸调整渲染目标，返回实际采用的像素尺寸
	Extent resize(Extent size);

	// 根据帧图计划准备图像和管线，并从上传清单读取初始数据
	void prepare(Plan plan, const Upload &upload);

	// 把本帧的刚体变换写入光栅与光追共用的实例数据，矩阵按列存放
	void updateInstances(std::span<const glm::mat4> transforms);

	// 提交一帧工作，返回各步骤的耗时，并在请求捕获时返回图像像素
	Result render(std::span<const std::byte> uniforms, bool capture);

	// 统计当前由分配器管理的资源字节数，供实验比较不同帧图占用的内存
	uint64_t allocatedBytes() const;

	// 读取验证层累计报告的错误数量
	unsigned errors() const;

  private:
	struct State;
	std::unique_ptr<State> state;
};
} // namespace dragon

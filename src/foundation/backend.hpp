#pragma once

#include "device.hpp"
#include "recorders.hpp"
#include <array>
#include <atomic>
#include <vma/vk_mem_alloc.h>

namespace dragon {
// 保存资源最后一次使用的阶段、访问方式和图像布局，供下一次使用时生成同步屏障
struct UsageState {
	VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_NONE;
	VkAccessFlags2 access = VK_ACCESS_2_NONE;
	VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
};
struct Buffer {
	VkBuffer handle{};
	VmaAllocation memory{};
	VkDeviceMemory nativeMemory{};
	void *mapped{};
};
struct Storage {
	Buffer buffer;
	VkImage image{};
	VkImageView view{};
	VmaAllocation imageMemory{};
	UsageState previous;
};
struct Pipeline {
	std::array<VkDescriptorSetLayout, 4> layouts{};
	std::array<VkDescriptorSet, 4> sets{};
	VkPipelineLayout layout{};
	VkPipeline handle{};
	Buffer shaderTable;
	std::array<VkStridedDeviceAddressRegionKHR, 4> regions{};
};
struct Acceleration {
	VkAccelerationStructureKHR handle{};
	Buffer storage;
};

// 将 Vulkan 错误码转成带有操作名称的异常，调用点可直接指出失败的接口
void check(VkResult result, const char *operation);

// 将帧图中的纹理格式转换成设备创建图像和视图时使用的格式
VkFormat pixelFormat(Format format);

// 保存与设备相关的原生对象，技术层只接触 device.hpp 中的类型
struct Device::State {
	SDL_Window *window{};
	unsigned workerCount = 1;
	std::unique_ptr<Recorders> recorders;
	std::filesystem::path shaderDirectory;
	DeviceFeatures features;
	Extent size{};
	VkInstance instance{};
	VkDebugUtilsMessengerEXT messenger{};
	std::atomic_uint validationErrors{};
	VkPhysicalDevice physical{};
	VkPhysicalDeviceProperties properties{};
	VkDevice device{};
	uint32_t family{}, transferFamily = VK_QUEUE_FAMILY_IGNORED;
	VkQueue transferQueue{};
	// 将较大的只读场景数据批量复制进本地显存，并把目标缓冲的使用权交给图形队列
	void uploadStatic(const Upload &upload, const std::vector<Id> &resources);
	VkQueue queue{}, computeQueue{};
	VkCommandBuffer computeCommand{}, earlyGraphics{};
	VkSemaphore computeTimeline{}, graphicsTimeline{};
	uint64_t graphicsValue = 0;
	uint64_t timelineValue = 0;
	bool allowAsync = true;
	unsigned drawBatch = UINT32_MAX;
	double recordMs = 0, mergeMs = 0;
	bool canExport = false;
	// 使用 CUDA 将输入缓冲扩展为内核输出，直接共享显存失败时改用暂存复制
	Buffer runExternal(const ExternalKernel &kernel, std::span<const std::byte> input);
	// 把 CPU 本帧的常量复制到各步骤共用的缓冲，在任一设备队列提交前完成
	void updateUniforms(std::span<const std::byte> uniforms);
	// 在第二条队列录制独立计算步骤，完成时发出递增的时间线信号
	void dispatchIndependent(Id index, unsigned queryIndex);
	// 收集指定数量的成对时间戳并转换为毫秒
	void collectTimes(Result &result, unsigned count);
	// 提交无需依赖计算结果的图形命令，使它们可以和第二条队列同时执行
	void submitEarlyGraphics();
	VmaAllocator allocator{};
	VkSurfaceKHR surface{};
	VkSwapchainKHR swapchain{};
	VkFormat swapFormat{};
	std::vector<VkImage> swapImages;
	std::vector<VkImageView> swapViews;
	OverlayState *overlay{};
	// 将缩小的图像登记为界面可读取的纹理
	void openPreview(Id resource);
	// 通知主线程丢弃引用旧图像的绘制数据，并释放纹理绑定
	void closePreview();

	// 为当前窗口准备绘制界面所需的管线和字体
	void openOverlay();
	// 释放与当前交换链关联的界面对象
	void closeOverlay();
	// 将最新的控件绘制数据叠加到指定图像上
	void drawOverlay(VkImageView view);
	std::vector<VkSemaphore> readyToPresent;
	VkSemaphore acquired{};
	VkCommandPool pool{};
	VkCommandBuffer command{};
	VkFence fence{};
	VkSampler sampler{};
	VkDescriptorPool descriptors{};
	VkQueryPool timestamps{};
	uint32_t timestampBits{};
	bool multiDraw{};
	Plan plan;
	std::vector<Storage> storage;
	std::vector<Pipeline> pipelines;
	std::vector<Acceleration> acceleration;
	std::vector<Buffer> buildBuffers;
	Buffer instanceInput, updateScratch;
	uint32_t instanceCount = 0;
	// 复用每个网格已有的三角形空间索引，只更新场景里各个实例的位置
	void refitWorld();

	// 释放渲染计划、交换链和设备级对象，可处理初始化中途失败的情况
	~State();

	// 创建实例、表面以及可用于绘制和计算的队列
	void initialize(bool validate);
	// 查询必需能力并优先选择独立显卡
	void selectDevice();
	// 启用选中设备支持的功能并取得图形队列
	void openDevice();
	// 创建一帧录制、同步和纹理采样共用的对象
	void createFrameObjects();
	// 重新选择交换链的格式、尺寸和缓冲数量
	Extent resize(Extent requested);
	// 释放与旧窗口尺寸相关的呈现资源
	void clearSwapchain();
	// 等待最近一次提交完成并开始录制命令
	void beginCommands();
	// 将录好的命令提交到图形队列，窗口模式可附带图像同步信号
	void submit(VkSemaphore wait = {}, VkSemaphore signal = {}, bool waitCompute = false);
	// 等待当前命令缓冲完成，以便主机安全读取结果
	void waitFrame();

	// 分配指定用途的缓冲，可选择映射到主机地址空间
	Buffer makeBuffer(size_t bytes, VkBufferUsageFlags usage, bool mapped, bool readback = false, size_t alignment = 1);
	// 释放缓冲句柄和它占用的内存
	void freeBuffer(Buffer &buffer);
	// 获取显卡用来定位缓冲内容的地址
	VkDeviceAddress address(VkBuffer buffer) const;
	// 为存活的资源创建缓冲或图像，上传场景数据并准备管线
	void prepare(Plan next, const Upload &upload);
	// 释放仅属于当前执行计划的对象
	void clearPlan();
	// 创建纹理和覆盖整个纹理的视图
	void makeTexture(Id index);
	// 根据网格顶点构建底层空间索引，再建立场景实例的顶层索引
	void buildWorld(const Upload &upload);
	// 记录一个空间索引的构建命令并返回其设备对象
	Acceleration buildIndex(const VkAccelerationStructureGeometryKHR &geometry, uint32_t count, VkAccelerationStructureTypeKHR type, bool moving = false);
	// 为一个步骤创建描述符、管线和着色器所需的资源绑定
	void makePipeline(Id index);
	// 绑定一个资源的图像视图、缓冲地址或光追索引，供着色程序在指定位置读取
	void writeBinding(Pipeline &pipeline, Use use);
	// 创建用于绘制三角形和记录深度的图形管线
	void makeRaster(Id index, const std::vector<VkPipelineShaderStageCreateInfo> &stages);
	// 创建光线追踪管线和指明命中、未命中程序位置的着色器表
	void makeTrace(Id index, const std::vector<VkPipelineShaderStageCreateInfo> &stages);
	// 根据前后两次访问的状态记录同步命令
	void transition(const Pass &pass, Use use, VkCommandBuffer destination = {});
	// 将一个步骤翻译为实际绘制、计算或复制命令
	void record(Id index);
	// 开始动态渲染并提交三角形绘制
	void draw(Id index);
	// 启动可以独立提交的计算步骤，时间戳编号与主队列的编号保持连续
	const Step *startIndependent(Result &result, unsigned &queryCount);
	// 录制一个帧图步骤及其资源屏障和性能时间戳
	void recordStep(const Step &step, unsigned imageIndex, Result &result, unsigned &queryCount);
	// 将本帧使用的交换链图像交给窗口，尺寸过期时在结果中标记重建请求
	void present(unsigned imageIndex, VkSemaphore ready, Result &result);
	// 执行一帧，在需要时将最终颜色从显卡读回内存
	Result render(std::span<const std::byte> uniforms, bool capture);
};
} // namespace dragon

#include "backend.hpp"
#include <SDL3/SDL_vulkan.h>
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace dragon {
namespace {
// 记录验证层报告的错误并输出诊断原文，计数器由设备实例持有
VKAPI_ATTR VkBool32 VKAPI_CALL reportError(VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
										   const VkDebugUtilsMessengerCallbackDataEXT *message, void *counter)
{
	if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
		++*static_cast<std::atomic_uint *>(counter);
	}
	std::cerr << message->pMessage << '\n';
	return VK_FALSE;
}

// 在驱动公布的扩展列表中查找指定扩展，供光线追踪路径选择所需的接口
bool hasExtension(const std::vector<VkExtensionProperties> &extensions, std::string_view name)
{
	for (const auto &extension : extensions) {
		if (extension.extensionName == name)
			return true;
	}
	return false;
}
} // namespace

// 将操作名称和驱动返回的错误码一起报告给调用者
void check(VkResult result, const char *operation)
{
	if (result != VK_SUCCESS) {
		throw std::runtime_error(std::string(operation) + " failed with Vulkan result " + std::to_string(result));
	}
}

// 建立原生设备，独占状态对象负责清理构造过程中已经创建的资源
Device::Device(SDL_Window *window, bool validate, const std::filesystem::path &shaderDirectory, unsigned workers, OverlayState *overlay, bool asyncCompute, unsigned drawBatch)
	: state(std::make_unique<State>())
{
	if (workers < 1 || workers > 32)
		throw std::invalid_argument("Worker count must be between 1 and 32");
	this->state->workerCount = workers;
	this->state->overlay = overlay;
	this->state->allowAsync = asyncCompute;
	this->state->drawBatch = std::max(1u, drawBatch);
	this->state->window = window;
	this->state->shaderDirectory = shaderDirectory;
	this->state->initialize(validate);
}

// 通过状态对象统一销毁所有 Vulkan 资源
Device::~Device() = default;

// 返回已启用的设备特性，供技术层选择兼容的渲染路径
const DeviceFeatures &Device::features() const
{
	return this->state->features;
}

// 调整设备输出尺寸并返回实际像素尺寸
Extent Device::resize(Extent size)
{
	return this->state->resize(size);
}

// 使用新的帧图和场景数据替换设备当前的执行计划
void Device::prepare(Plan plan, const Upload &upload)
{
	this->state->prepare(std::move(plan), upload);
}

// 提交一帧并按调用者的要求读回图像
Result Device::render(std::span<const std::byte> uniforms, bool capture)
{
	return this->state->render(uniforms, capture);
}

// 汇总分配器统计的实际资源字节数，排除预留但尚未分给资源的空闲显存
uint64_t Device::allocatedBytes() const
{
	VmaTotalStatistics totals{};
	vmaCalculateStatistics(this->state->allocator, &totals);
	return totals.total.statistics.allocationBytes;
}

// 返回验证层自设备创建以来报告的错误总数
unsigned Device::errors() const
{
	return this->state->validationErrors.load();
}

// 创建 Vulkan 实例和可选的窗口表面，再初始化选中的显卡
void Device::State::initialize(bool validate)
{
	VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
	app.pApplicationName = "Dragon Renderer";
	app.apiVersion = VK_API_VERSION_1_3;
	std::vector<const char *> extensions;
	if (this->window) {
		uint32_t count = 0;
		auto names = SDL_Vulkan_GetInstanceExtensions(&count);
		if (!names)
			throw std::runtime_error(SDL_GetError());
		extensions.assign(names, names + count);
	}
	const char *layer = "VK_LAYER_KHRONOS_validation";
	VkDebugUtilsMessengerCreateInfoEXT debug{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
	debug.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
	debug.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
	debug.pfnUserCallback = reportError;
	debug.pUserData = &this->validationErrors;

	VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
	info.pApplicationInfo = &app;
	if (validate) {
		extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
		info.ppEnabledLayerNames = &layer;
		info.enabledLayerCount = 1;
		info.pNext = &debug;
	}
	info.ppEnabledExtensionNames = extensions.data();
	info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
	check(vkCreateInstance(&info, nullptr, &this->instance), "Create instance");
	if (validate) {
		auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(this->instance, "vkCreateDebugUtilsMessengerEXT"));
		check(create(this->instance, &debug, nullptr, &this->messenger), "Create validation messenger");
	}
	if (this->window && !SDL_Vulkan_CreateSurface(this->window, this->instance, nullptr, &this->surface)) {
		throw std::runtime_error(SDL_GetError());
	}
	this->selectDevice();
	this->openDevice();
	this->createFrameObjects();
}

// 在支持 Vulkan 1.3 和所需队列的设备中优先选择独立显卡
void Device::State::selectDevice()
{
	uint32_t count = 0;
	check(vkEnumeratePhysicalDevices(this->instance, &count, nullptr), "Count devices");
	std::vector<VkPhysicalDevice> devices(count);
	check(vkEnumeratePhysicalDevices(this->instance, &count, devices.data()), "List devices");
	int best = -1;
	for (auto candidate : devices) {
		VkPhysicalDeviceProperties properties;
		vkGetPhysicalDeviceProperties(candidate, &properties);
		if (properties.apiVersion < VK_API_VERSION_1_3)
			continue;
		VkPhysicalDeviceVulkan13Features modern{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
		VkPhysicalDeviceVulkan12Features previous{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &modern};
		VkPhysicalDeviceFeatures2 supported{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &previous};
		vkGetPhysicalDeviceFeatures2(candidate, &supported);
		if (!modern.dynamicRendering || !modern.synchronization2 || !previous.timelineSemaphore || !modern.maintenance4)
			continue;
		uint32_t families = 0;
		vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, nullptr);
		std::vector<VkQueueFamilyProperties> queues(families);
		vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, queues.data());
		for (uint32_t index = 0; index < families; ++index) {
			constexpr VkQueueFlags required = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
			if ((queues[index].queueFlags & required) != required)
				continue;
			VkBool32 present = VK_TRUE;
			if (this->surface)
				check(vkGetPhysicalDeviceSurfaceSupportKHR(candidate, index, this->surface, &present), "Query presentation");
			if (!present)
				continue;
			int score = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2 : 1;
			if (score > best) {
				best = score;
				this->physical = candidate;
				this->properties = properties;
				this->family = index;
				this->transferFamily = VK_QUEUE_FAMILY_IGNORED;
				if (this->allowAsync) {
					for (uint32_t candidateFamily = 0; candidateFamily < families; ++candidateFamily) {
						VkQueueFlags flags = queues[candidateFamily].queueFlags;
						if ((flags & VK_QUEUE_TRANSFER_BIT) && !(flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))) {
							this->transferFamily = candidateFamily;
							break;
						}
					}
				}
				this->features.transferQueue = this->transferFamily != VK_QUEUE_FAMILY_IGNORED;
				this->timestampBits = queues[index].timestampValidBits;
				this->features.asyncCompute = this->allowAsync && queues[index].queueCount > 1;
			}
		}
	}
	if (!this->physical)
		throw std::runtime_error("No compatible Vulkan 1.3 device");
	this->features.gpu = this->properties.deviceName;
}

// 创建队列并按设备支持情况启用光线查询、光追管线和显存地址功能
void Device::State::openDevice()
{
	uint32_t count = 0;
	check(vkEnumerateDeviceExtensionProperties(this->physical, nullptr, &count, nullptr), "Count extensions");
	std::vector<VkExtensionProperties> supported(count);
	check(vkEnumerateDeviceExtensionProperties(this->physical, nullptr, &count, supported.data()), "List extensions");

	VkPhysicalDeviceRayTracingPipelineFeaturesKHR tracing{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
	VkPhysicalDeviceRayQueryFeaturesKHR query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR, &tracing};
	VkPhysicalDeviceAccelerationStructureFeaturesKHR acceleration{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &query};
	VkPhysicalDeviceVulkan12Features version12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &acceleration};
	VkPhysicalDeviceFeatures2 available{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &version12};
	vkGetPhysicalDeviceFeatures2(this->physical, &available);
	bool canBuild = version12.bufferDeviceAddress && acceleration.accelerationStructure &&
					hasExtension(supported, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) && hasExtension(supported, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
	this->features.query = canBuild && query.rayQuery && hasExtension(supported, VK_KHR_RAY_QUERY_EXTENSION_NAME);
	this->features.trace = canBuild && tracing.rayTracingPipeline && hasExtension(supported, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);

	std::vector<const char *> extensions;
	VkPhysicalDeviceVulkan13Features modern{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
	modern.dynamicRendering = modern.synchronization2 = modern.maintenance4 = VK_TRUE;
	version12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &modern};
	version12.timelineSemaphore = VK_TRUE;
	if (this->features.query || this->features.trace) {
		version12.bufferDeviceAddress = VK_TRUE;
		extensions.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
		extensions.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
		acceleration = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
		acceleration.accelerationStructure = VK_TRUE;
		modern.pNext = &acceleration;
		if (this->features.query) {
			query = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
			query.rayQuery = VK_TRUE;
			acceleration.pNext = &query;
			extensions.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
		}
		if (this->features.trace) {
			tracing = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR, acceleration.pNext};
			tracing.rayTracingPipeline = VK_TRUE;
			acceleration.pNext = &tracing;
			extensions.push_back(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
		}
	}
	if (this->surface)
		extensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
#ifdef DRAGON_WITH_CUDA
	this->canExport = hasExtension(supported, "VK_KHR_external_memory_win32") && hasExtension(supported, "VK_KHR_external_semaphore_win32");
	if (this->canExport) {
		extensions.push_back("VK_KHR_external_memory_win32");
		extensions.push_back("VK_KHR_external_semaphore_win32");
	}
#endif
	float priorities[]{1.f, 1.f};
	VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
	queueInfo.queueFamilyIndex = this->family;
	queueInfo.queueCount = this->features.asyncCompute ? 2 : 1;
	queueInfo.pQueuePriorities = priorities;
	VkPhysicalDeviceFeatures enabled{};
	enabled.multiDrawIndirect = available.features.multiDrawIndirect;
	enabled.shaderStorageImageExtendedFormats = available.features.shaderStorageImageExtendedFormats;
	this->multiDraw = enabled.multiDrawIndirect;
	VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &version12};
	info.pEnabledFeatures = &enabled;
	std::vector<VkDeviceQueueCreateInfo> queueRequests{queueInfo};
	if (this->features.transferQueue) {
		auto transfer = queueInfo;
		transfer.queueFamilyIndex = this->transferFamily;
		transfer.queueCount = 1;
		queueRequests.push_back(transfer);
	}
	info.queueCreateInfoCount = uint32_t(queueRequests.size());
	info.pQueueCreateInfos = queueRequests.data();
	info.enabledExtensionCount = uint32_t(extensions.size());
	info.ppEnabledExtensionNames = extensions.data();
	check(vkCreateDevice(this->physical, &info, nullptr, &this->device), "Create logical device");
	vkGetDeviceQueue(this->device, this->family, 0, &this->queue);

	if (this->features.transferQueue)
		vkGetDeviceQueue(this->device, this->transferFamily, 0, &this->transferQueue);
	if (this->features.asyncCompute)
		vkGetDeviceQueue(this->device, this->family, 1, &this->computeQueue);
	VmaAllocatorCreateInfo memory{};
	memory.instance = this->instance;
	memory.device = this->device;
	memory.physicalDevice = this->physical;
	memory.vulkanApiVersion = VK_API_VERSION_1_3;
	if (version12.bufferDeviceAddress)
		memory.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
	check(vmaCreateAllocator(&memory, &this->allocator), "Create memory allocator");
}

// 创建可重复使用的主命令缓冲、提交栅栏以及采样深度图所用的采样器
void Device::State::createFrameObjects()
{
	VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
	pool.queueFamilyIndex = this->family;
	check(vkCreateCommandPool(this->device, &pool, nullptr, &this->pool), "Create command pool");
	VkCommandBufferAllocateInfo command{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
	command.commandPool = this->pool;
	command.commandBufferCount = 1;
	check(vkAllocateCommandBuffers(this->device, &command, &this->command), "Allocate command buffer");
	VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	fence.flags = VK_FENCE_CREATE_SIGNALED_BIT;
	check(vkCreateFence(this->device, &fence, nullptr, &this->fence), "Create frame fence");
	VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
	check(vkCreateSemaphore(this->device, &semaphore, nullptr, &this->acquired), "Create acquire semaphore");
	if (this->computeQueue) {
		VkSemaphoreTypeCreateInfo timeline{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
		timeline.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
		semaphore.pNext = &timeline;
		check(vkCreateSemaphore(this->device, &semaphore, nullptr, &this->computeTimeline), "Create compute timeline");
		check(vkCreateSemaphore(this->device, &semaphore, nullptr, &this->graphicsTimeline), "Create graphics timeline");
		check(vkAllocateCommandBuffers(this->device, &command, &this->computeCommand), "Allocate compute commands");
		check(vkAllocateCommandBuffers(this->device, &command, &this->earlyGraphics), "Allocate independent graphics commands");
	}
	VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
	sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
	check(vkCreateSampler(this->device, &sampler, nullptr, &this->sampler), "Create shadow sampler");
}

// 只等待当前命令缓冲对应的提交，随后可以安全重用它占用的资源
void Device::State::waitFrame()
{
	check(vkWaitForFences(this->device, 1, &this->fence, VK_TRUE, UINT64_MAX), "Wait for frame");
}

// 清空命令池并开始一次录制，栅栏留到实际提交时重置
void Device::State::beginCommands()
{
	this->waitFrame();
	check(vkResetCommandPool(this->device, this->pool, 0), "Reset command pool");
	VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	check(vkBeginCommandBuffer(this->command, &begin), "Begin command buffer");
}

// 结束录制并提交到图形队列，交换链图像在首次复制前等待窗口系统交还所有权
void Device::State::submit(VkSemaphore wait, VkSemaphore signal, bool waitCompute)
{
	check(vkEndCommandBuffer(this->command), "End command buffer");
	VkCommandBufferSubmitInfo command{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
	command.commandBuffer = this->command;
	VkSemaphoreSubmitInfo input{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO}, output{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
	input.semaphore = wait;
	input.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	output.semaphore = signal;
	output.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
	submit.commandBufferInfoCount = 1;
	submit.pCommandBufferInfos = &command;
	std::vector<VkSemaphoreSubmitInfo> waits;
	if (wait)
		waits.push_back(input);
	if (waitCompute) {
		VkSemaphoreSubmitInfo compute{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
		compute.semaphore = this->computeTimeline;
		compute.value = this->timelineValue;
		compute.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
		waits.push_back(compute);
	}
	submit.waitSemaphoreInfoCount = uint32_t(waits.size());
	submit.pWaitSemaphoreInfos = waits.data();
	std::vector<VkSemaphoreSubmitInfo> signals;
	if (signal)
		signals.push_back(output);
	if (this->graphicsTimeline) {
		VkSemaphoreSubmitInfo finished{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
		finished.semaphore = this->graphicsTimeline;
		finished.value = ++this->graphicsValue;
		finished.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
		signals.push_back(finished);
	}
	submit.signalSemaphoreInfoCount = uint32_t(signals.size());
	submit.pSignalSemaphoreInfos = signals.data();
	check(vkResetFences(this->device, 1, &this->fence), "Reset frame fence");
	check(vkQueueSubmit2(this->queue, 1, &submit, this->fence), "Submit frame");
}

// 按使用关系的逆序释放设备、窗口表面、调试回调和实例
Device::State::~State()
{
	if (this->device) {
		vkDeviceWaitIdle(this->device);
		this->clearPlan();
		this->clearSwapchain();
		vkDestroySampler(this->device, this->sampler, nullptr);
		vkDestroyFence(this->device, this->fence, nullptr);
		vkDestroySemaphore(this->device, this->graphicsTimeline, nullptr);
		vkDestroySemaphore(this->device, this->computeTimeline, nullptr);
		vkDestroySemaphore(this->device, this->acquired, nullptr);
		vkDestroyCommandPool(this->device, this->pool, nullptr);
		if (this->allocator)
			vmaDestroyAllocator(this->allocator);
		vkDestroyDevice(this->device, nullptr);
	}
	if (this->surface)
		SDL_Vulkan_DestroySurface(this->instance, this->surface, nullptr);
	if (this->messenger) {
		auto destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(this->instance, "vkDestroyDebugUtilsMessengerEXT"));
		destroy(this->instance, this->messenger, nullptr);
	}
	if (this->instance)
		vkDestroyInstance(this->instance, nullptr);
}
} // namespace dragon

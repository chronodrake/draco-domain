#include "backend.hpp"
#ifdef DRAGON_WITH_CUDA
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <cstring>
#include <cuda.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <windows.h>

#include <vulkan/vulkan_win32.h>

namespace dragon {
namespace {
// 将 CUDA 错误翻译成驱动给出的说明，保留失败操作的名称
void checkCuda(CUresult status, const char *operation)
{
	if (status == CUDA_SUCCESS)
		return;
	const char *reason = nullptr;
	cuGetErrorString(status, &reason);
	throw ExternalComputeError(std::string(operation) + ": " + (reason ? reason : "CUDA driver error"));
}

struct CudaSession {
	HMODULE driver{};
	CUdevice device{};
	CUcontext context{};
	CUstream stream{};
	CUmodule module{};
	CUfunction kernel{};
	bool pushed = false;

	// 在创建本次任务的线程上释放流和模块，再归还 CUDA 主上下文
	~CudaSession()
	{
		if (this->stream) {
			cuStreamSynchronize(this->stream);
			cuStreamDestroy(this->stream);
		}
		if (this->module)
			cuModuleUnload(this->module);
		if (this->pushed) {
			CUcontext previous;
			cuCtxPopCurrent(&previous);
		}
		if (this->context)
			cuDevicePrimaryCtxRelease(this->device);
		if (this->driver)
			FreeLibrary(this->driver);
	}

	// 用设备唯一编号匹配 Vulkan 和 CUDA 看到的同一块显卡，加载构建阶段生成的内核
	void open(VkPhysicalDevice physical, const std::filesystem::path &path, const std::string &entry)
	{
		VkPhysicalDeviceIDProperties identity{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
		VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &identity};
		vkGetPhysicalDeviceProperties2(physical, &properties);
		this->driver = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
		if (!this->driver)
			throw ExternalComputeError("NVIDIA driver is unavailable");
		checkCuda(cuInit(0), "Initialize CUDA");
		int count = 0;
		checkCuda(cuDeviceGetCount(&count), "Count CUDA devices");
		bool matched = false;
		for (int index = 0; index < count; ++index) {
			CUdevice candidate;
			CUuuid uuid;
			checkCuda(cuDeviceGet(&candidate, index), "Find CUDA device");
			checkCuda(cuDeviceGetUuid(&uuid, candidate), "Read CUDA UUID");
			if (std::memcmp(uuid.bytes, identity.deviceUUID, VK_UUID_SIZE) == 0) {
				this->device = candidate;
				matched = true;
				break;
			}
		}
		if (!matched)
			throw ExternalComputeError("CUDA cannot access the selected Vulkan adapter");
		checkCuda(cuDevicePrimaryCtxRetain(&this->context, this->device), "Retain CUDA context");
		checkCuda(cuCtxPushCurrent(this->context), "Enter CUDA context");
		this->pushed = true;
		checkCuda(cuStreamCreate(&this->stream, CU_STREAM_NON_BLOCKING), "Create CUDA stream");
		std::ifstream file(path, std::ios::binary);
		if (!file)
			throw ExternalComputeError("Missing PTX: " + path.string());
		std::string code{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
		checkCuda(cuModuleLoadData(&this->module, code.c_str()), "Load CUDA module");
		checkCuda(cuModuleGetFunction(&this->kernel, this->module, entry.c_str()), "Find CUDA kernel");
	}

	// 将缓冲起始地址和样本数作为内核参数，每组线程计算二百五十六个样本
	void dispatch(CUdeviceptr address, unsigned items)
	{
		void *parameters[]{&address, &items};
		checkCuda(cuLaunchKernel(this->kernel, (items + 255) / 256, 1, 1, 256, 1, 1, 0, this->stream, parameters, nullptr), "Launch CUDA kernel");
	}
};

struct CudaMemory {
	CUdeviceptr address{};
	CUexternalMemory external{};
	CUexternalSemaphore semaphore{};
	// 先释放映射得到的设备地址，再释放导入的原生内存和同步对象
	~CudaMemory()
	{
		if (this->address)
			cuMemFree(this->address);
		if (this->external)
			cuDestroyExternalMemory(this->external);
		if (this->semaphore)
			cuDestroyExternalSemaphore(this->semaphore);
	}
};

struct SharedBuffer {
	VkDevice device;
	VkQueue queue;
	Buffer buffer{};
	VkDeviceSize allocationSize{};
	VkSemaphore timeline{};
	VkCommandPool pool{};
	VkFence fence{};
	VkCommandBuffer release{}, acquire{};

	// 收回临时命令和同步对象，成功交给渲染计划的缓冲会在返回前移出
	~SharedBuffer()
	{
		vkQueueWaitIdle(this->queue);
		vkDestroyFence(this->device, this->fence, nullptr);
		vkDestroyCommandPool(this->device, this->pool, nullptr);
		vkDestroySemaphore(this->device, this->timeline, nullptr);
		vkDestroyBuffer(this->device, this->buffer.handle, nullptr);
		vkFreeMemory(this->device, this->buffer.nativeMemory, nullptr);
	}

	// 创建可导出的独占分配，将网络输入写入显存开头，余下空间留给 CUDA 写入
	void allocate(VkPhysicalDevice physical, size_t bytes, std::span<const std::byte> input)
	{
		VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
		external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
		VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external};
		info.size = bytes;
		info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
		check(vkCreateBuffer(this->device, &info, nullptr, &this->buffer.handle), "Create external buffer");
		VkMemoryRequirements requirements;
		vkGetBufferMemoryRequirements(this->device, this->buffer.handle, &requirements);
		VkPhysicalDeviceMemoryProperties memory;
		vkGetPhysicalDeviceMemoryProperties(physical, &memory);
		unsigned type = UINT32_MAX;
		for (unsigned index = 0; index < memory.memoryTypeCount; ++index) {
			auto flags = memory.memoryTypes[index].propertyFlags;
			if (!(requirements.memoryTypeBits & (1u << index)) || !(flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
				continue;
			type = index;
			if (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
				break;
		}
		if (type == UINT32_MAX)
			throw ExternalComputeError("No mappable export memory type");
		VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
		dedicated.buffer = this->buffer.handle;
		VkExportMemoryAllocateInfo exported{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, &dedicated};
		exported.handleTypes = external.handleTypes;
		VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &exported};
		this->allocationSize = allocation.allocationSize = requirements.size;
		allocation.memoryTypeIndex = type;
		check(vkAllocateMemory(this->device, &allocation, nullptr, &this->buffer.nativeMemory), "Allocate external memory");
		check(vkBindBufferMemory(this->device, this->buffer.handle, this->buffer.nativeMemory, 0), "Bind external memory");
		void *mapped = nullptr;
		check(vkMapMemory(this->device, this->buffer.nativeMemory, 0, VK_WHOLE_SIZE, 0, &mapped), "Map network inputs");
		std::memcpy(mapped, input.data(), input.size());
		VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
		range.memory = this->buffer.nativeMemory;
		range.size = VK_WHOLE_SIZE;
		VkResult flushed = vkFlushMappedMemoryRanges(this->device, 1, &range);
		vkUnmapMemory(this->device, this->buffer.nativeMemory);
		check(flushed, "Flush network inputs");
	}

	// 分配时间线信号量及两条短命令，分别用于将资源交给 CUDA 和取回计算结果
	void prepareSync(unsigned family)
	{
		VkExportSemaphoreCreateInfo exported{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
		exported.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
		VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, &exported};
		type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
		VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type};
		check(vkCreateSemaphore(this->device, &info, nullptr, &this->timeline), "Create external timeline");
		VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
		poolInfo.queueFamilyIndex = family;
		check(vkCreateCommandPool(this->device, &poolInfo, nullptr, &this->pool), "Create handoff pool");
		VkCommandBuffer commands[2]{};
		VkCommandBufferAllocateInfo allocation{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
		allocation.commandPool = this->pool;
		allocation.commandBufferCount = 2;
		check(vkAllocateCommandBuffers(this->device, &allocation, commands), "Allocate handoff commands");
		this->release = commands[0];
		this->acquire = commands[1];
		VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
		check(vkCreateFence(this->device, &fence, nullptr, &this->fence), "Create handoff fence");
	}

	// 将显存和时间线导出为 Windows 句柄，CUDA 导入后由本进程关闭这两份句柄
	void importCuda(CudaMemory &imported, size_t bytes) const
	{
		auto exportMemory = reinterpret_cast<PFN_vkGetMemoryWin32HandleKHR>(vkGetDeviceProcAddr(this->device, "vkGetMemoryWin32HandleKHR"));
		auto exportSemaphore = reinterpret_cast<PFN_vkGetSemaphoreWin32HandleKHR>(vkGetDeviceProcAddr(this->device, "vkGetSemaphoreWin32HandleKHR"));
		VkMemoryGetWin32HandleInfoKHR memory{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR};
		memory.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
		memory.memory = this->buffer.nativeMemory;
		HANDLE handle{};
		check(exportMemory(this->device, &memory, &handle), "Export memory handle");
		CUDA_EXTERNAL_MEMORY_HANDLE_DESC external{};
		external.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32;
		external.handle.win32.handle = handle;
		external.size = this->allocationSize;
		external.flags = CUDA_EXTERNAL_MEMORY_DEDICATED;
		CUresult status = cuImportExternalMemory(&imported.external, &external);
		CloseHandle(handle);
		checkCuda(status, "Import external memory");
		CUDA_EXTERNAL_MEMORY_BUFFER_DESC mapping{};
		mapping.size = bytes;
		checkCuda(cuExternalMemoryGetMappedBuffer(&imported.address, imported.external, &mapping), "Map external memory");

		VkSemaphoreGetWin32HandleInfoKHR semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR};
		semaphore.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
		semaphore.semaphore = this->timeline;
		check(exportSemaphore(this->device, &semaphore, &handle), "Export timeline handle");
		CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC sync{};
		sync.type = CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_WIN32;
		sync.handle.win32.handle = handle;
		status = cuImportExternalSemaphore(&imported.semaphore, &sync);
		CloseHandle(handle);
		checkCuda(status, "Import external timeline");
	}

	// 值一表示 Vulkan 已交出缓冲，值二表示 CUDA 完成写入且 Vulkan 可以取回所有权
	void transfer(unsigned family, bool toCuda) const
	{
		VkCommandBuffer command = toCuda ? this->release : this->acquire;
		VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
		check(vkBeginCommandBuffer(command, &begin), "Begin handoff");
		VkBufferMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
		barrier.buffer = this->buffer.handle;
		barrier.size = VK_WHOLE_SIZE;
		barrier.srcQueueFamilyIndex = toCuda ? family : VK_QUEUE_FAMILY_EXTERNAL;
		barrier.dstQueueFamilyIndex = toCuda ? VK_QUEUE_FAMILY_EXTERNAL : family;
		if (toCuda) {
			barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
			barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
		}
		else {
			barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
			barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
		}
		VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
		dependency.bufferMemoryBarrierCount = 1;
		dependency.pBufferMemoryBarriers = &barrier;
		vkCmdPipelineBarrier2(command, &dependency);
		check(vkEndCommandBuffer(command), "End handoff");
		VkCommandBufferSubmitInfo commands{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
		commands.commandBuffer = command;
		VkSemaphoreSubmitInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
		semaphore.semaphore = this->timeline;
		semaphore.value = toCuda ? 1 : 2;
		semaphore.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
		VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
		submit.commandBufferInfoCount = 1;
		submit.pCommandBufferInfos = &commands;
		if (toCuda) {
			submit.signalSemaphoreInfoCount = 1;
			submit.pSignalSemaphoreInfos = &semaphore;
		}
		else {
			submit.waitSemaphoreInfoCount = 1;
			submit.pWaitSemaphoreInfos = &semaphore;
		}
		check(vkQueueSubmit2(this->queue, 1, &submit, toCuda ? VK_NULL_HANDLE : this->fence), "Submit handoff");
		if (!toCuda)
			check(vkWaitForFences(this->device, 1, &this->fence, VK_TRUE, UINT64_MAX), "Wait for acquired buffer");
	}
};

// CUDA 和 Vulkan 交替持有同一块显存，内核计算的结果可以直接作为 Vulkan 存储缓冲使用
Buffer executeShared(SharedBuffer &shared, CudaSession &cuda, VkPhysicalDevice physical, unsigned family,
					 const ExternalKernel &kernel, std::span<const std::byte> input)
{
	shared.allocate(physical, kernel.bytes, input);
	shared.prepareSync(family);
	CudaMemory imported;
	shared.importCuda(imported, kernel.bytes);
	shared.transfer(family, true);
	CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS wait{};
	wait.params.fence.value = 1;
	checkCuda(cuWaitExternalSemaphoresAsync(&imported.semaphore, &wait, 1, cuda.stream), "Wait for Vulkan inputs");
	cuda.dispatch(imported.address, kernel.items);
	CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS signal{};
	signal.params.fence.value = 2;
	checkCuda(cuSignalExternalSemaphoresAsync(&imported.semaphore, &signal, 1, cuda.stream), "Publish CUDA output");
	checkCuda(cuStreamSynchronize(cuda.stream), "Finish model preparation");
	shared.transfer(family, false);
	auto buffer = shared.buffer;
	shared.buffer = {};
	return buffer;
}
} // namespace

// 优先使用外部显存执行内核，无法共享时将 CUDA 计算结果暂存到主机可见的 Vulkan 缓冲
Buffer Device::State::runExternal(const ExternalKernel &kernel, std::span<const std::byte> input)
{
	CudaSession cuda;
	cuda.open(this->physical, this->shaderDirectory / kernel.program, kernel.entry);
	if (this->canExport && !kernel.staging) {
		SharedBuffer shared{this->device, this->queue};
		try {
			auto result = executeShared(shared, cuda, this->physical, this->family, kernel, input);
			this->features.externalBackend = "cuda-external";
			return result;
		}
		catch (const std::exception &error) {
			std::cerr << "CUDA staging fallback: " << error.what() << '\n';
		}
	}
	CudaMemory memory;
	checkCuda(cuMemAlloc(&memory.address, kernel.bytes), "Allocate CUDA staging buffer");
	checkCuda(cuMemcpyHtoD(memory.address, input.data(), input.size()), "Copy network inputs to CUDA");
	cuda.dispatch(memory.address, kernel.items);
	checkCuda(cuStreamSynchronize(cuda.stream), "Finish staged inference");
	Buffer result = this->makeBuffer(kernel.bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
	try {
		checkCuda(cuMemcpyDtoH(result.mapped, memory.address, kernel.bytes), "Copy CUDA results to Vulkan");
		check(vmaFlushAllocation(this->allocator, result.memory, 0, VK_WHOLE_SIZE), "Flush staged inference");
	}
	catch (...) {
		this->freeBuffer(result);
		throw;
	}
	this->features.externalBackend = "cuda-staging";
	return result;
}
} // namespace dragon
#else
namespace dragon {
// 在未配置 CUDA 开发组件的构建中通知调用方使用已有权重完成推理
Buffer Device::State::runExternal(const ExternalKernel &, std::span<const std::byte>)
{
	throw ExternalComputeError("CUDA was not enabled at build time");
}
} // namespace dragon
#endif

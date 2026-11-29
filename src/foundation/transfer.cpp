#include "backend.hpp"
#include <cstring>

namespace dragon {
namespace {
// 一次场景上传所需的临时对象，传输队列仍在使用这些对象时先等待该队列完成
struct TransferBatch {
	VkDevice device;
	VkQueue queue;
	VmaAllocator allocator;
	Buffer staging;
	VkCommandPool pool{};
	VkCommandBuffer command{};
	VkSemaphore finished{};
	bool pending = false;

	// 释放上传缓冲、命令和跨队列信号，可处理初始化中途失败的情况
	~TransferBatch()
	{
		if (this->pending)
			vkQueueWaitIdle(this->queue);
		vkDestroySemaphore(this->device, this->finished, nullptr);
		vkDestroyCommandPool(this->device, this->pool, nullptr);
		if (this->staging.handle)
			vmaDestroyBuffer(this->allocator, this->staging.handle, this->staging.memory);
	}

	// 用传输队列所属的队列族分配专用命令缓冲，只在本批复制期间使用一次
	void begin(uint32_t family)
	{
		VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
		check(vkCreateSemaphore(this->device, &semaphore, nullptr, &this->finished), "Create upload signal");
		VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
		poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
		poolInfo.queueFamilyIndex = family;
		check(vkCreateCommandPool(this->device, &poolInfo, nullptr, &this->pool), "Create transfer command pool");

		VkCommandBufferAllocateInfo allocation{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
		allocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		allocation.commandPool = this->pool;
		allocation.commandBufferCount = 1;
		check(vkAllocateCommandBuffers(this->device, &allocation, &this->command), "Allocate upload command");
		VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
		beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		check(vkBeginCommandBuffer(this->command, &beginInfo), "Begin scene upload");
	}

	// 在全部复制和所有权释放完成后发出信号，让图形队列接收这些缓冲
	void submit()
	{
		check(vkEndCommandBuffer(this->command), "Finish upload command");
		VkCommandBufferSubmitInfo work{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
		work.commandBuffer = this->command;
		VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
		signal.semaphore = this->finished;
		signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
		VkSubmitInfo2 submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
		submitInfo.commandBufferInfoCount = submitInfo.signalSemaphoreInfoCount = 1;
		submitInfo.pCommandBufferInfos = &work;
		submitInfo.pSignalSemaphoreInfos = &signal;
		check(vkQueueSubmit2(this->queue, 1, &submitInfo, {}), "Submit scene upload");
		this->pending = true;
	}
};

// 对一批缓冲同时记录队列族之间的所有权移交，释放和接收两端使用相同的缓冲范围
void recordTransfer(VkCommandBuffer command, const std::vector<VkBufferMemoryBarrier2> &barriers)
{
	VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
	dependency.bufferMemoryBarrierCount = uint32_t(barriers.size());
	dependency.pBufferMemoryBarriers = barriers.data();
	vkCmdPipelineBarrier2(command, &dependency);
}
} // namespace

// 把较大的静态数组打包到共享暂存区，由专用传输队列复制到显存，再交给图形队列使用
void Device::State::uploadStatic(const Upload &upload, const std::vector<Id> &resources)
{
	size_t bytes = 0;
	for (Id index : resources)
		bytes += this->plan.resources[index].bytes;
	TransferBatch batch{this->device, this->transferQueue, this->allocator};
	batch.staging = this->makeBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
	batch.begin(this->transferFamily);

	std::vector<VkBufferMemoryBarrier2> barriers;
	size_t offset = 0;
	for (Id index : resources) {
		const Resource &resource = this->plan.resources[index];
		auto source = upload.buffers.at(resource.name);
		if (source.size() != resource.bytes || source.size() % 4)
			throw std::invalid_argument("Invalid scene upload range: " + resource.name);
		std::memcpy(static_cast<std::byte *>(batch.staging.mapped) + offset, source.data(), source.size());
		VkBuffer target = this->storage[index].buffer.handle;
		VkBufferCopy region{offset, 0, source.size()};
		vkCmdCopyBuffer(batch.command, batch.staging.handle, target, 1, &region);
		offset += source.size();

		VkBufferMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
		barrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
		barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
		barrier.srcQueueFamilyIndex = this->transferFamily;
		barrier.dstQueueFamilyIndex = this->family;
		barrier.buffer = target;
		barrier.size = VK_WHOLE_SIZE;
		barriers.push_back(barrier);
	}
	check(vmaFlushAllocation(this->allocator, batch.staging.memory, 0, VK_WHOLE_SIZE), "Flush scene staging buffer");
	recordTransfer(batch.command, barriers);
	batch.submit();

	this->beginCommands();
	for (auto &barrier : barriers) {
		barrier.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
		barrier.srcAccessMask = 0;
		barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
		barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
	}
	recordTransfer(this->command, barriers);
	this->submit(batch.finished);
	this->waitFrame();
	batch.pending = false;
}
} // namespace dragon

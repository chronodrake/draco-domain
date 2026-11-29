#include "recorders.hpp"
#include "backend.hpp"
#include <algorithm>
#include <chrono>

namespace dragon {
// 保存渲染线程已经创建的设备，辅助命令最终提交到同一队列族
Recorders::Recorders(VkDevice device, uint32_t family)
	: device(device), family(family)
{
}

// 先唤醒并收回工作线程，确保销毁命令池时已经没有录制者
Recorders::~Recorders()
{
	{
		std::lock_guard lock(this->mutex);
		this->closing = true;
	}
	this->available.notify_all();
	for (auto &worker : this->workers) {
		if (worker.thread.joinable())
			worker.thread.join();
		vkDestroyCommandPool(this->device, worker.pool, nullptr);
	}
}

// 在渲染线程中预先分配命令缓冲，工作线程只负责录制
void Recorders::start(unsigned count, unsigned passCount)
{
	this->workers.resize(count);
	for (unsigned index = 0; index < count; ++index) {
		auto &worker = this->workers[index];
		VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
		pool.queueFamilyIndex = this->family;
		pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
		check(vkCreateCommandPool(this->device, &pool, nullptr, &worker.pool), "Create worker command pool");
		VkCommandBufferAllocateInfo buffers{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
		buffers.commandPool = worker.pool;
		buffers.commandBufferCount = passCount;
		buffers.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
		worker.commands.resize(passCount);
		check(vkAllocateCommandBuffers(this->device, &buffers, worker.commands.data()), "Allocate worker command buffers");
		worker.thread = std::thread(&Recorders::run, this, index);
	}
}

// 同一批次的线程共享只读数据，代数编号使已经处理该批次的线程继续等待
void Recorders::run(unsigned index)
{
	uint64_t completed = 0;
	std::unique_lock lock(this->mutex);
	while (true) {
		while (!this->closing && completed == this->generation)
			this->available.wait(lock);
		if (this->closing)
			return;
		completed = this->generation;
		if (index >= this->active)
			continue;
		DrawBatch work = this->batch;
		unsigned active = this->active;
		lock.unlock();
		try {
			this->record(index, work, active);
		}
		catch (...) {
			this->workers[index].failure = std::current_exception();
		}
		lock.lock();
		--this->remaining;
		if (!this->remaining)
			this->finished.notify_one();
	}
}

// 告知辅助命令缓冲它将继承的颜色和深度格式，为各命令段设置相同的视口和裁剪范围
void Recorders::record(unsigned index, const DrawBatch &work, unsigned active)
{
	auto command = this->workers[index].commands[work.pass];
	check(vkResetCommandBuffer(command, 0), "Reset worker command buffer");
	VkCommandBufferInheritanceRenderingInfo targets{VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO};
	targets.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
	targets.depthAttachmentFormat = work.depth;
	if (work.color != VK_FORMAT_UNDEFINED) {
		targets.colorAttachmentCount = 1;
		targets.pColorAttachmentFormats = &work.color;
	}
	VkCommandBufferInheritanceInfo inheritance{VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO, &targets};
	VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT | VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
	begin.pInheritanceInfo = &inheritance;
	check(vkBeginCommandBuffer(command, &begin), "Begin worker command buffer");
	vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_GRAPHICS, work.pipeline);
	vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_GRAPHICS, work.layout, 0, 4, work.sets.data(), 0, nullptr);
	VkViewport viewport{0, 0, float(work.extent.width), float(work.extent.height), 0, 1};
	VkRect2D area{{0, 0}, work.extent};
	vkCmdSetViewport(command, 0, 1, &viewport);
	vkCmdSetScissor(command, 0, 1, &area);

	unsigned first = unsigned(uint64_t(work.count) * index / active);
	unsigned end = unsigned(uint64_t(work.count) * (index + 1) / active);
	while (first < end) {
		unsigned count = std::min(work.limit, end - first);
		vkCmdDrawIndirect(command, work.indirect, VkDeviceSize(first) * sizeof(VkDrawIndirectCommand), count, sizeof(VkDrawIndirectCommand));
		first += count;
	}
	check(vkEndCommandBuffer(command), "Finish worker command buffer");
}

// 等待所有命令段结束，按范围起点顺序合并，使不同线程数量产生相同的绘制顺序
RecordingTime Recorders::execute(VkCommandBuffer primary, const DrawBatch &batch)
{
	std::unique_lock lock(this->mutex);
	auto start = std::chrono::steady_clock::now();
	this->batch = batch;
	this->active = std::min(unsigned(this->workers.size()), batch.count);
	this->remaining = this->active;
	++this->generation;
	this->available.notify_all();
	while (this->remaining)
		this->finished.wait(lock);
	auto recorded = std::chrono::steady_clock::now();
	std::vector<VkCommandBuffer> segments;
	for (unsigned index = 0; index < this->active; ++index) {
		const auto &worker = this->workers[index];
		if (worker.failure)
			std::rethrow_exception(worker.failure);
		segments.push_back(worker.commands[batch.pass]);
	}
	if (!segments.empty())
		vkCmdExecuteCommands(primary, unsigned(segments.size()), segments.data());
	auto end = std::chrono::steady_clock::now();
	return {std::chrono::duration<double, std::milli>(recorded - start).count(), std::chrono::duration<double, std::milli>(end - recorded).count()};
}
} // namespace dragon

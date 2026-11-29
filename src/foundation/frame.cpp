#include "backend.hpp"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace dragon {
namespace {
// 按步骤类型和访问目的选取同步阶段，图像的布局说明显卡接下来如何使用这张图
UsageState nextState(Job job, Access access)
{
	auto shader = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
	if (job == Job::overlay)
		shader = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
	if (job == Job::trace)
		shader = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
	if (job == Job::raster)
		shader = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
	switch (access) {
		case Access::colorUpdate:
			return {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
		case Access::uniform:
			return {shader, VK_ACCESS_2_UNIFORM_READ_BIT};
		case Access::sample:
			return {shader, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
		case Access::shaderRead:
		case Access::vertexRead:
			return {shader, VK_ACCESS_2_SHADER_STORAGE_READ_BIT, VK_IMAGE_LAYOUT_GENERAL};
		case Access::shaderWrite:
			return {shader, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL};
		case Access::shaderUpdate:
			return {shader, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL};
		case Access::indirect:
			return {VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT};
		case Access::color:
			return {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
		case Access::depth:
			return {VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
					VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL};
		case Access::copySource:
			return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
		case Access::copyDestination:
			return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL};
		case Access::hostRead:
			return {VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT};
		case Access::present:
			return {VK_PIPELINE_STAGE_2_NONE, 0, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR};
		case Access::accelerationWrite:
			return {VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR};
		case Access::accelerationRead:
			return {shader, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR};
	}
	throw std::invalid_argument("Unknown access");
}
} // namespace

// 在资源改变用途前记录同步屏障，使前一阶段的写入对下一阶段可见
void Device::State::transition(const Pass &pass, Use use, VkCommandBuffer destination)
{
	auto &slot = this->storage[use.id];
	const auto &resource = this->plan.resources[use.id];
	auto next = nextState(pass.job, use.access);
	Storage &owner = this->storage[this->plan.textureOwners.at(use.id)];
	auto previous = owner.previous;
	owner.previous = next;
	if (resource.kind == Kind::acceleration)
		return; // 构建命令末尾已将索引设为可读
	VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
	VkImageMemoryBarrier2 image{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
	VkBufferMemoryBarrier2 buffer{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
	if (slot.image) {
		image.srcStageMask = previous.stage;
		image.srcAccessMask = previous.access;
		image.oldLayout = previous.layout;
		image.dstStageMask = next.stage;
		image.dstAccessMask = next.access;
		image.newLayout = next.layout;
		image.srcQueueFamilyIndex = image.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		image.image = slot.image;
		image.subresourceRange = {VkImageAspectFlags(resource.format == Format::depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1};
		dependency.imageMemoryBarrierCount = 1;
		dependency.pImageMemoryBarriers = &image;
	}
	else {
		buffer.srcStageMask = previous.stage;
		buffer.srcAccessMask = previous.access;
		buffer.dstStageMask = next.stage;
		buffer.dstAccessMask = next.access;
		buffer.srcQueueFamilyIndex = buffer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		buffer.buffer = slot.buffer.handle;
		buffer.size = VK_WHOLE_SIZE;
		dependency.bufferMemoryBarrierCount = 1;
		dependency.pBufferMemoryBarriers = &buffer;
	}
	vkCmdPipelineBarrier2(destination ? destination : this->command, &dependency);
}

// 将深度和颜色目标交给动态渲染接口，按步骤声明选择直接绘制或读取显卡生成的绘制命令
void Device::State::draw(Id index)
{
	auto &pass = this->plan.passes[index];
	VkRenderingInfo render{VK_STRUCTURE_TYPE_RENDERING_INFO};
	render.renderArea.extent = {this->size.width, this->size.height};
	render.layerCount = 1;
	VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO}, depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
	VkBuffer indirect{};
	for (auto use : pass.uses) {
		auto &storage = this->storage[use.id];
		if (use.access == Access::indirect)
			indirect = storage.buffer.handle;
		if (use.access == Access::color) {
			color.imageView = storage.view;
			color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
			color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
			color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
			render.colorAttachmentCount = 1;
			render.pColorAttachments = &color;
		}
		if (use.access == Access::depth) {
			depth.imageView = storage.view;
			depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
			depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
			depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
			depth.clearValue.depthStencil.depth = 1;
			render.pDepthAttachment = &depth;
		}
	}
	if (indirect && this->recorders) {
		render.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
		const auto &pipeline = this->pipelines[index];
		DrawBatch batch{pipeline.handle, pipeline.layout, pipeline.sets, indirect, render.renderArea.extent,
						VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, pass.count,
						this->multiDraw ? std::min(this->drawBatch, this->properties.limits.maxDrawIndirectCount) : 1, index};
		for (const auto &use : pass.uses) {
			if (use.access == Access::color)
				batch.color = pixelFormat(this->plan.resources[use.id].format);
			if (use.access == Access::depth)
				batch.depth = pixelFormat(this->plan.resources[use.id].format);
		}
		vkCmdBeginRendering(this->command, &render);
		auto time = this->recorders->execute(this->command, batch);
		this->recordMs += time.record;
		this->mergeMs += time.merge;
		vkCmdEndRendering(this->command);
		return;
	}
	vkCmdBeginRendering(this->command, &render);
	VkViewport viewport{0, 0, float(this->size.width), float(this->size.height), 0, 1};
	vkCmdSetViewport(this->command, 0, 1, &viewport);
	vkCmdSetScissor(this->command, 0, 1, &render.renderArea);
	if (indirect) {
		uint32_t batchLimit = this->multiDraw ? std::min(this->drawBatch, this->properties.limits.maxDrawIndirectCount) : 1;
		for (uint32_t first = 0; first < pass.count;) {
			uint32_t count = std::min(batchLimit, pass.count - first);
			vkCmdDrawIndirect(this->command, indirect, VkDeviceSize(first) * sizeof(VkDrawIndirectCommand), count, sizeof(VkDrawIndirectCommand));
			first += count;
		}
	}
	else
		vkCmdDraw(this->command, pass.count, 1, 0, 0);
	vkCmdEndRendering(this->command);
}

// 按计划的工作类型记录命令，截图使用紧密排列的四通道八位像素
void Device::State::record(Id index)
{
	const auto &pass = this->plan.passes[index];
	const auto &pipeline = this->pipelines[index];
	VkPipelineBindPoint binding = VK_PIPELINE_BIND_POINT_COMPUTE;
	if (pass.job == Job::raster)
		binding = VK_PIPELINE_BIND_POINT_GRAPHICS;
	if (pass.job == Job::trace)
		binding = VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR;
	if (pipeline.handle) {
		vkCmdBindPipeline(this->command, binding, pipeline.handle);
		vkCmdBindDescriptorSets(this->command, binding, pipeline.layout, 0, 4, pipeline.sets.data(), 0, nullptr);
	}
	switch (pass.job) {
		case Job::updateInstances:
			this->refitWorld();
			break;
		case Job::raster:
			this->draw(index);
			break;
		case Job::compute:
			if (pass.count)
				vkCmdDispatch(this->command, pass.count, pass.groupsY, pass.groupsZ);
			else
				vkCmdDispatch(this->command, (this->size.width + pass.pixelsPerGroup - 1) / pass.pixelsPerGroup, (this->size.height + pass.pixelsPerGroup - 1) / pass.pixelsPerGroup, 1);
			break;
		case Job::trace: {
			auto trace = reinterpret_cast<PFN_vkCmdTraceRaysKHR>(vkGetDeviceProcAddr(this->device, "vkCmdTraceRaysKHR"));
			const auto &table = pipeline.regions;
			trace(this->command, &table[0], &table[1], &table[2], &table[3], this->size.width, this->size.height, 1);
			break;
		}
		case Job::drawStatistics: {
			VkBufferCopy copy{0, 0, VkDeviceSize(pass.count) * sizeof(VkDrawIndirectCommand)};
			vkCmdCopyBuffer(this->command, this->storage[pass.uses[0].id].buffer.handle,
							this->storage[pass.uses[1].id].buffer.handle, 1, &copy);
			this->transition(pass, {pass.uses[1].id, Access::hostRead});
			break;
		}
		case Job::capture: {
			VkBufferImageCopy copy{};
			copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
			copy.imageExtent = {this->size.width, this->size.height, 1};
			vkCmdCopyImageToBuffer(this->command, this->storage[pass.uses[0].id].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
								   this->storage[pass.uses[1].id].buffer.handle, 1, &copy);
			this->transition(pass, {pass.uses[1].id, Access::hostRead});
			break;
		}
		case Job::blit: {
			VkImageBlit copy{};
			copy.srcSubresource = copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
			copy.srcOffsets[1] = copy.dstOffsets[1] = {int(this->size.width), int(this->size.height), 1};
			vkCmdBlitImage(this->command, this->storage[pass.uses[0].id].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
						   this->storage[pass.uses[1].id].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy, VK_FILTER_NEAREST);
			break;
		}
		case Job::overlay:
			this->drawOverlay(this->storage[pass.uses.front().id].view);
			break;
		case Job::present:
			break; // 窗口系统在队列提交后接收已经切换到呈现布局的图像
	}
}

// 把本帧参数写入所有作为统一缓冲读取的资源，主机写入在提交两条设备队列之前完成
void Device::State::updateUniforms(std::span<const std::byte> uniforms)
{
	std::vector<bool> updated(this->storage.size());
	for (const Step &step : this->plan.steps) {
		for (const Use &use : step.transitions) {
			if (use.access != Access::uniform || updated[use.id])
				continue;
			const Resource &resource = this->plan.resources[use.id];
			if (uniforms.size() != resource.bytes)
				throw std::invalid_argument("Frame parameter size mismatch");
			Storage &storage = this->storage[use.id];
			std::memcpy(storage.buffer.mapped, uniforms.data(), uniforms.size());
			check(vmaFlushAllocation(this->allocator, storage.buffer.memory, 0, VK_WHOLE_SIZE), "Flush frame data");
			storage.previous = {VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT};
			updated[use.id] = true;
		}
	}
}

// 在独立的计算队列生成间接绘制命令，使用时间线的当前值标记这次工作的完成点
void Device::State::dispatchIndependent(Id index, unsigned queryIndex)
{
	const auto &pass = this->plan.passes[index];
	const auto &pipeline = this->pipelines[index];
	VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	check(vkBeginCommandBuffer(this->computeCommand, &begin), "Begin asynchronous compute");
	if (this->timestamps) {
		vkCmdResetQueryPool(this->computeCommand, this->timestamps, queryIndex, 2);
		vkCmdWriteTimestamp2(this->computeCommand, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, this->timestamps, queryIndex);
	}
	for (const Use &use : pass.uses)
		this->transition(pass, use, this->computeCommand);
	vkCmdBindPipeline(this->computeCommand, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.handle);
	vkCmdBindDescriptorSets(this->computeCommand, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout, 0, 4, pipeline.sets.data(), 0, nullptr);
	vkCmdDispatch(this->computeCommand, pass.count, 1, 1);
	if (this->timestamps)
		vkCmdWriteTimestamp2(this->computeCommand, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, this->timestamps, queryIndex + 1);
	check(vkEndCommandBuffer(this->computeCommand), "End asynchronous compute");

	VkCommandBufferSubmitInfo command{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
	command.commandBuffer = this->computeCommand;
	VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
	signal.semaphore = this->computeTimeline;
	signal.value = ++this->timelineValue;
	signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
	submit.commandBufferInfoCount = 1;
	submit.pCommandBufferInfos = &command;
	submit.signalSemaphoreInfoCount = 1;
	submit.pSignalSemaphoreInfos = &signal;
	VkSemaphoreSubmitInfo history{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
	if (this->graphicsValue) {
		history.semaphore = this->graphicsTimeline;
		history.value = this->graphicsValue;
		history.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
		submit.waitSemaphoreInfoCount = 1;
		submit.pWaitSemaphoreInfos = &history;
	}
	check(vkQueueSubmit2(this->computeQueue, 1, &submit, {}), "Submit asynchronous compute");
}

// 把独立的图形步骤提前提交，后续使用计算结果的绘制命令使用另一个主命令缓冲
void Device::State::submitEarlyGraphics()
{
	check(vkEndCommandBuffer(this->command), "End independent graphics");
	VkCommandBufferSubmitInfo command{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
	command.commandBuffer = this->command;
	VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
	submit.commandBufferInfoCount = 1;
	submit.pCommandBufferInfos = &command;
	check(vkQueueSubmit2(this->queue, 1, &submit, {}), "Submit independent graphics");
	std::swap(this->command, this->earlyGraphics);
	VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	check(vkBeginCommandBuffer(this->command, &begin), "Begin dependent graphics");
}

// 在可以独立开始的计算步骤中选择一个交给第二条队列，返回已录制的步骤供主队列跳过
const Step *Device::State::startIndependent(Result &result, unsigned &queryCount)
{
	const Step *independent = nullptr;
	if (this->computeQueue) {
		for (const auto &step : this->plan.steps) {
			const Pass &pass = this->plan.passes[step.pass];
			if (pass.job == Job::compute && pass.independentCompute && this->plan.parents[step.pass].empty()) {
				independent = &step;
				this->dispatchIndependent(step.pass, queryCount);
				if (this->timestamps) {
					queryCount += 2;
					result.times.push_back({pass.name, 0});
				}
				break;
			}
		}
	}
	return independent;
}

// 依次切换资源用途、录制绘制命令并写入起止时间，交换链图像通过本帧取得的编号定位
void Device::State::recordStep(const Step &step, unsigned imageIndex, Result &result, unsigned &queryCount)
{
	const Pass &pass = this->plan.passes[step.pass];
	if (this->timestamps) {
		vkCmdResetQueryPool(this->command, this->timestamps, queryCount, 2);
		vkCmdWriteTimestamp2(this->command, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, this->timestamps, queryCount++);
	}
	for (auto use : step.transitions) {
		auto &storage = this->storage[use.id];
		const auto &resource = this->plan.resources[use.id];
		if (resource.kind == Kind::swap && use.access == Access::copyDestination) {
			storage.image = this->swapImages.at(imageIndex);
			storage.view = this->swapViews.at(imageIndex);
			storage.previous = {};
		}
		this->transition(pass, use);
	}
	this->record(step.pass);
	if (this->timestamps) {
		vkCmdWriteTimestamp2(this->command, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, this->timestamps, queryCount++);
		result.times.push_back({pass.name, 0});
	}
}

// 将完成的交换链图像交还窗口系统，窗口尺寸发生变化时通知应用重新创建相应资源
void Device::State::present(unsigned imageIndex, VkSemaphore ready, Result &result)
{
	if (this->surface) {
		VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
		present.waitSemaphoreCount = 1;
		present.pWaitSemaphores = &ready;
		present.swapchainCount = 1;
		present.pSwapchains = &this->swapchain;
		present.pImageIndices = &imageIndex;
		VkResult status = vkQueuePresentKHR(this->queue, &present);
		if (status == VK_ERROR_OUT_OF_DATE_KHR || status == VK_SUBOPTIMAL_KHR)
			result.resized = true;
		else
			check(status, "Present frame");
	}
}

// 更新帧参数，执行已编排的步骤，最后收集显卡时间戳和调用方请求的图像
Result Device::State::render(std::span<const std::byte> uniforms, bool capture)
{
	Result result;
	this->recordMs = this->mergeMs = 0;
	this->waitFrame();
	uint32_t imageIndex = 0;
	if (this->surface) {
		VkResult status = vkAcquireNextImageKHR(this->device, this->swapchain, UINT64_MAX, this->acquired, {}, &imageIndex);
		if (status == VK_ERROR_OUT_OF_DATE_KHR) {
			result.resized = true;
			return result;
		}
		if (status == VK_SUBOPTIMAL_KHR)
			result.resized = true;
		else
			check(status, "Acquire swapchain image");
	}

	this->beginCommands();
	uint32_t queryCount = 0;
	this->updateUniforms(uniforms);
	const Step *independent = this->startIndependent(result, queryCount);
	Buffer *output = nullptr;
	Buffer *draws = nullptr;
	unsigned drawCount = 0;
	for (const auto &step : this->plan.steps) {
		const auto &pass = this->plan.passes[step.pass];
		if (&step == independent) {
			if (independent != &this->plan.steps.front())
				this->submitEarlyGraphics();
			continue;
		}
		if ((pass.job == Job::capture || pass.job == Job::drawStatistics) && !capture)
			continue;
		if (pass.job == Job::drawStatistics) {
			draws = &this->storage[pass.uses.at(1).id].buffer;
			drawCount = pass.count;
		}
		if (pass.job == Job::capture)
			output = &this->storage[pass.uses.at(1).id].buffer;
		this->recordStep(step, imageIndex, result, queryCount);
	}
	VkSemaphore ready = this->surface ? this->readyToPresent[imageIndex] : VK_NULL_HANDLE;
	this->submit(this->surface ? this->acquired : VK_NULL_HANDLE, ready, independent != nullptr);
	this->present(imageIndex, ready, result);
	this->waitFrame();
	if (draws) {
		check(vmaInvalidateAllocation(this->allocator, draws->memory, 0, VK_WHOLE_SIZE), "Read visible draw counts");
		auto commands = static_cast<const VkDrawIndirectCommand *>(draws->mapped);
		for (unsigned index = 0; index < drawCount; ++index) {
			if (commands[index].vertexCount == 0)
				continue;
			++result.drawnClusters;
			result.drawnTriangles += commands[index].vertexCount / 3;
		}
	}
	if (output) {
		check(vmaInvalidateAllocation(this->allocator, output->memory, 0, VK_WHOLE_SIZE), "Invalidate captured pixels");
		auto pixels = static_cast<const uint8_t *>(output->mapped);
		result.rgba.assign(pixels, pixels + size_t(this->size.width) * this->size.height * 4);
	}
	result.recordMs = this->recordMs;
	result.mergeMs = this->mergeMs;
	this->collectTimes(result, queryCount);
	return result;
}
// 读取每个步骤的开始和结束时间，依据队列提供的有效位数处理计数器回绕
void Device::State::collectTimes(Result &result, unsigned queryCount)
{
	if (queryCount) {
		std::vector<uint64_t> times(queryCount);
		check(vkGetQueryPoolResults(this->device, this->timestamps, 0, queryCount, times.size() * sizeof(uint64_t), times.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "Read GPU timestamps");
		uint64_t mask = UINT64_MAX >> (64 - this->timestampBits);
		for (size_t index = 0; index < result.times.size(); ++index) {
			uint64_t ticks = (times[index * 2 + 1] - times[index * 2]) & mask;
			result.times[index].milliseconds = double(ticks) * this->properties.limits.timestampPeriod * 1e-6;
		}
	}
}
} // namespace dragon

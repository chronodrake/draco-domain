#define VMA_IMPLEMENTATION
#include "backend.hpp"
#include <cstring>
#include <stdexcept>

namespace dragon {
// 返回每种帧图纹理在显卡上的像素表示，未指定格式的资源使用独立的缓冲分配
VkFormat pixelFormat(Format format)
{
	switch (format) {
		case Format::tileDepth:
			return VK_FORMAT_R32_SFLOAT;
		case Format::depth:
			return VK_FORMAT_D32_SFLOAT;
		case Format::id:
			return VK_FORMAT_R32_UINT;
		case Format::hdr:
			return VK_FORMAT_R16G16B16A16_SFLOAT;
		case Format::rgba:
			return VK_FORMAT_R8G8B8A8_UNORM;
		default:
			return VK_FORMAT_UNDEFINED;
	}
}

// 根据缓冲的用途选择显存，主机需要写入或读回时保留一个可访问的映射地址
Buffer Device::State::makeBuffer(size_t bytes, VkBufferUsageFlags usage, bool mapped, bool readback, size_t alignment)
{
	Buffer buffer;
	VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
	info.size = bytes;
	info.usage = usage;
	VmaAllocationCreateInfo allocation{};
	allocation.usage = VMA_MEMORY_USAGE_AUTO;
	if (mapped) {
		allocation.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT;
		allocation.flags |= readback ? VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT : VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
	}
	VmaAllocationInfo mapping{};
	check(vmaCreateBufferWithAlignment(this->allocator, &info, &allocation, alignment, &buffer.handle, &buffer.memory, &mapping), "Allocate buffer");
	buffer.mapped = mapping.pMappedData;
	return buffer;
}

// 同时释放缓冲和分配器为它保留的内存，并清空持有的句柄
void Device::State::freeBuffer(Buffer &buffer)
{
	if (buffer.nativeMemory) {
		vkDestroyBuffer(this->device, buffer.handle, nullptr);
		vkFreeMemory(this->device, buffer.nativeMemory, nullptr);
	}
	else if (buffer.handle)
		vmaDestroyBuffer(this->allocator, buffer.handle, buffer.memory);
	buffer = {};
}

// 查询显卡访问缓冲起始位置时使用的地址，供空间索引和着色器表使用
VkDeviceAddress Device::State::address(VkBuffer buffer) const
{
	VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
	info.buffer = buffer;
	return vkGetBufferDeviceAddress(this->device, &info);
}

// 根据帧图声明的实际访问方式为图像添加相应的绘制、采样或传输用途
void Device::State::makeTexture(Id index)
{
	const Resource &resource = this->plan.resources[index];
	Storage &storage = this->storage[index];
	VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
	info.imageType = VK_IMAGE_TYPE_2D;
	info.format = pixelFormat(resource.format);
	info.extent = {(this->size.width + resource.divisor - 1) / resource.divisor, (this->size.height + resource.divisor - 1) / resource.divisor, 1};
	info.mipLevels = 1;
	info.arrayLayers = 1;
	info.samples = VK_SAMPLE_COUNT_1_BIT;
	for (const Step &step : this->plan.steps)
		for (const Use &use : step.transitions) {
			if (use.id != index)
				continue;
			switch (use.access) {
				case Access::depth:
					info.usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
					break;
				case Access::color:
					info.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
					break;
				case Access::copySource:
					info.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
					break;
				case Access::copyDestination:
					info.usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
					break;
				case Access::sample:
					info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
					break;
				default:
					info.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
					break;
			}
		}
	VmaAllocationCreateInfo memory{};
	memory.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	check(vmaCreateImage(this->allocator, &info, &memory, &storage.image, &storage.imageMemory, nullptr), "Allocate texture");
	VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
	view.image = storage.image;
	view.viewType = VK_IMAGE_VIEW_TYPE_2D;
	view.format = info.format;
	view.subresourceRange = {VkImageAspectFlags(resource.format == Format::depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1};
	check(vkCreateImageView(this->device, &view, nullptr, &storage.view), "Create image view");
}

// 为计划中有使用者的资源分配内存，静态数据在创建管线前一次性上传
void Device::State::prepare(Plan next, const Upload &upload)
{
	this->waitFrame();
	this->clearPlan();
	this->plan = std::move(next);
	std::vector<Id> transfers;
	this->storage.resize(this->plan.resources.size());
	this->pipelines.resize(this->plan.passes.size());
	if (this->workerCount > 1) {
		this->recorders = std::make_unique<Recorders>(this->device, this->family);
		this->recorders->start(this->workerCount, unsigned(this->plan.passes.size()));
	}
	for (Id index = 0; index < this->storage.size(); ++index) {
		if (this->plan.lives[index].first < 0)
			continue;
		const auto &resource = this->plan.resources[index];
		if (resource.kind == Kind::texture) {
			Id owner = this->plan.textureOwners.at(index);
			if (owner == index)
				this->makeTexture(index);
			else {
				this->storage[index].image = this->storage[owner].image;
				this->storage[index].view = this->storage[owner].view;
			}
			if (resource.name == "viewer preview")
				this->openPreview(index);
			continue;
		}
		if (resource.kind != Kind::buffer && resource.kind != Kind::tensor)
			continue;
		bool readback = false;
		VkBufferUsageFlags usage = 0;
		for (const auto &step : this->plan.steps)
			for (auto use : step.transitions) {
				if (use.id != index)
					continue;
				switch (use.access) {
					case Access::uniform:
						usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
						break;
					case Access::indirect:
						usage |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
						break;
					case Access::copySource:
						usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
						break;
					case Access::copyDestination:
						usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
						readback = true;
						break;
					default:
						usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
						break;
				}
			}
		if (resource.name == upload.positions)
			usage |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
		auto &slot = this->storage[index];
		if (resource.name == upload.external.buffer) {
			slot.buffer = this->runExternal(upload.external, upload.buffers.at(resource.name));
			continue;
		}
		bool staticUpload = this->transferQueue && resource.bytes >= 65536 && resource.name != "instance transforms" && upload.buffers.contains(resource.name);
		if (staticUpload) {
			slot.buffer = this->makeBuffer(resource.bytes, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
			transfers.push_back(index);
			continue;
		}
		slot.buffer = this->makeBuffer(resource.bytes, usage, resource.imported || readback, readback);
		auto found = upload.buffers.find(resource.name);
		if (found != upload.buffers.end()) {
			if (found->second.size() != resource.bytes)
				throw std::invalid_argument("Upload size mismatch: " + resource.name);
			std::memcpy(slot.buffer.mapped, found->second.data(), resource.bytes);
			check(vmaFlushAllocation(this->allocator, slot.buffer.memory, 0, VK_WHOLE_SIZE), "Flush scene data");
			slot.previous = {VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT};
		}
	}
	if (!transfers.empty())
		this->uploadStatic(upload, transfers);
	if (!upload.geometry.empty())
		this->buildWorld(upload);
	uint32_t capacity = uint32_t(this->plan.steps.size()) * 16;
	std::vector<VkDescriptorPoolSize> sizes{{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, capacity}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, capacity}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, capacity}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, capacity}};
	if (!this->acceleration.empty())
		sizes.push_back({VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, capacity});
	VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
	pool.maxSets = capacity;
	pool.poolSizeCount = uint32_t(sizes.size());
	pool.pPoolSizes = sizes.data();
	check(vkCreateDescriptorPool(this->device, &pool, nullptr, &this->descriptors), "Create descriptor pool");
	for (const auto &step : this->plan.steps)
		if (!this->plan.passes[step.pass].shaders.empty())
			this->makePipeline(step.pass);
	if (this->timestampBits) {
		VkQueryPoolCreateInfo queries{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
		queries.queryType = VK_QUERY_TYPE_TIMESTAMP;
		queries.queryCount = uint32_t(this->plan.steps.size()) * 2;
		check(vkCreateQueryPool(this->device, &queries, nullptr, &this->timestamps), "Create timestamp pool");
	}
}

// 先释放引用资源的管线和描述符，再销毁空间索引、图像和缓冲
void Device::State::clearPlan()
{
	this->closePreview();
	this->features.externalBackend.clear();
	this->recorders.reset();
	this->freeBuffer(this->instanceInput);
	this->freeBuffer(this->updateScratch);
	this->instanceCount = 0;
	vkDestroyQueryPool(this->device, this->timestamps, nullptr);
	this->timestamps = {};
	vkDestroyDescriptorPool(this->device, this->descriptors, nullptr);
	this->descriptors = {};
	for (auto &pipeline : this->pipelines) {
		vkDestroyPipeline(this->device, pipeline.handle, nullptr);
		vkDestroyPipelineLayout(this->device, pipeline.layout, nullptr);
		for (auto layout : pipeline.layouts)
			vkDestroyDescriptorSetLayout(this->device, layout, nullptr);
		this->freeBuffer(pipeline.shaderTable);
	}
	auto destroy = reinterpret_cast<PFN_vkDestroyAccelerationStructureKHR>(vkGetDeviceProcAddr(this->device, "vkDestroyAccelerationStructureKHR"));
	for (auto entry = this->acceleration.rbegin(); entry != this->acceleration.rend(); ++entry) {
		if (entry->handle)
			destroy(this->device, entry->handle, nullptr);
		this->freeBuffer(entry->storage);
	}
	for (auto &buffer : this->buildBuffers)
		this->freeBuffer(buffer);
	for (auto &slot : this->storage) {
		if (slot.imageMemory)
			vkDestroyImageView(this->device, slot.view, nullptr);
		if (slot.imageMemory)
			vmaDestroyImage(this->allocator, slot.image, slot.imageMemory);
		this->freeBuffer(slot.buffer);
	}
	this->buildBuffers.clear();
	this->acceleration.clear();
	this->storage.clear();
	this->pipelines.clear();
}
} // namespace dragon

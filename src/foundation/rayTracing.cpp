#include "backend.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace dragon {
namespace {
// 将字节数向上取整为驱动要求的对齐倍数
VkDeviceSize alignSize(VkDeviceSize size, VkDeviceSize alignment)
{
	return ((size + alignment - 1) / alignment) * alignment;
}

// 让刚刚建立的空间索引可供后续索引构建和着色器读取
void finishBuild(VkCommandBuffer command)
{
	VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
	barrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
	barrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
	barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	barrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
	VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
	dependency.memoryBarrierCount = 1;
	dependency.pMemoryBarriers = &barrier;
	vkCmdPipelineBarrier2(command, &dependency);
}
} // namespace

// 按三角形或实例的数量分配索引和临时内存，并记录驱动提供的构建命令
Acceleration Device::State::buildIndex(const VkAccelerationStructureGeometryKHR &geometry, uint32_t count, VkAccelerationStructureTypeKHR type, bool moving)
{
	auto getSizes = reinterpret_cast<PFN_vkGetAccelerationStructureBuildSizesKHR>(vkGetDeviceProcAddr(this->device, "vkGetAccelerationStructureBuildSizesKHR"));
	auto create = reinterpret_cast<PFN_vkCreateAccelerationStructureKHR>(vkGetDeviceProcAddr(this->device, "vkCreateAccelerationStructureKHR"));
	auto build = reinterpret_cast<PFN_vkCmdBuildAccelerationStructuresKHR>(vkGetDeviceProcAddr(this->device, "vkCmdBuildAccelerationStructuresKHR"));

	VkAccelerationStructureBuildGeometryInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
	info.type = type;
	info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
	if (moving)
		info.flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
	info.geometryCount = 1;
	info.pGeometries = &geometry;
	VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
	getSizes(this->device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &count, &sizes);

	VkPhysicalDeviceAccelerationStructurePropertiesKHR limits{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
	VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &limits};
	vkGetPhysicalDeviceProperties2(this->physical, &properties);
	if (moving)
		this->updateScratch = this->makeBuffer(sizes.updateScratchSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
											   false, false, limits.minAccelerationStructureScratchOffsetAlignment);
	this->buildBuffers.push_back(this->makeBuffer(sizes.buildScratchSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
												  false, false, limits.minAccelerationStructureScratchOffsetAlignment));
	info.scratchData.deviceAddress = this->address(this->buildBuffers.back().handle);

	Acceleration result;
	result.storage = this->makeBuffer(sizes.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, false);
	VkAccelerationStructureCreateInfoKHR object{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
	object.type = type;
	object.size = sizes.accelerationStructureSize;
	object.buffer = result.storage.handle;
	VkResult status = create(this->device, &object, nullptr, &result.handle);
	if (status != VK_SUCCESS) {
		this->freeBuffer(result.storage);
		check(status, "Create acceleration structure");
	}
	info.dstAccelerationStructure = result.handle;
	VkAccelerationStructureBuildRangeInfoKHR range{count, 0, 0, 0};
	const VkAccelerationStructureBuildRangeInfoKHR *ranges = &range;
	build(this->command, 1, &info, &ranges);
	finishBuild(this->command);
	return result;
}

// 每个网格先建立三角形索引，再把这些索引作为实例组成覆盖整个场景的顶层索引
void Device::State::buildWorld(const Upload &upload)
{
	VkDeviceAddress vertices = 0;
	for (Id index = 0; index < this->plan.resources.size(); ++index) {
		if (this->plan.resources[index].name == upload.positions)
			vertices = this->address(this->storage[index].buffer.handle);
	}
	if (!vertices)
		throw std::invalid_argument("Missing ray tracing geometry");
	auto getAddress = reinterpret_cast<PFN_vkGetAccelerationStructureDeviceAddressKHR>(vkGetDeviceProcAddr(this->device, "vkGetAccelerationStructureDeviceAddressKHR"));
	this->beginCommands();
	std::vector<VkAccelerationStructureInstanceKHR> instances;
	for (const Geometry &mesh : upload.geometry) {
		if (!mesh.count || mesh.count % 3 || mesh.first % 3 || mesh.first / 3 > 0xffffff)
			throw std::invalid_argument("Invalid ray tracing mesh range");
		VkAccelerationStructureGeometryKHR geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
		geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
		geometry.flags = mesh.alphaTest ? 0 : VK_GEOMETRY_OPAQUE_BIT_KHR;
		auto &triangles = geometry.geometry.triangles;
		triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
		triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
		triangles.vertexData.deviceAddress = vertices + VkDeviceSize(mesh.first) * mesh.stride;
		triangles.vertexStride = mesh.stride;
		triangles.maxVertex = mesh.count - 1;
		triangles.indexType = VK_INDEX_TYPE_NONE_KHR;
		this->acceleration.push_back(this->buildIndex(geometry, mesh.count / 3, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR));

		VkAccelerationStructureDeviceAddressInfoKHR address{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
		address.accelerationStructure = this->acceleration.back().handle;
		VkAccelerationStructureInstanceKHR instance{};
		instance.transform.matrix[0][0] = instance.transform.matrix[1][1] = instance.transform.matrix[2][2] = 1;
		instance.mask = mesh.visibleToRays ? 255 : 0;
		instance.instanceCustomIndex = mesh.first / 3;
		instance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
		instance.accelerationStructureReference = getAddress(this->device, &address);
		instances.push_back(instance);
	}

	size_t bytes = instances.size() * sizeof(instances.front());
	this->buildBuffers.push_back(this->makeBuffer(bytes, VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, true));
	size_t instanceBufferIndex = this->buildBuffers.size() - 1;
	auto &input = this->buildBuffers[instanceBufferIndex];
	std::memcpy(input.mapped, instances.data(), bytes);
	check(vmaFlushAllocation(this->allocator, input.memory, 0, VK_WHOLE_SIZE), "Flush scene instances");
	VkAccelerationStructureGeometryKHR geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
	geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
	geometry.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
	geometry.geometry.instances.data.deviceAddress = this->address(input.handle);
	this->acceleration.push_back(this->buildIndex(geometry, uint32_t(instances.size()), VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, upload.movingInstances));
	if (upload.movingInstances) {
		this->instanceCount = uint32_t(instances.size());
		// 构建临时缓冲数组可能扩容，这里按编号重新查找实例输入
		std::swap(this->instanceInput, this->buildBuffers[instanceBufferIndex]);
	}
	this->submit();
	this->waitFrame();
	for (auto &buffer : this->buildBuffers)
		this->freeBuffer(buffer);
	this->buildBuffers.clear();
}

// 写入供顶点着色器和光追索引共同使用的姿态，渲染线程在上一帧完成后调用
void Device::updateInstances(std::span<const glm::mat4> transforms)
{
	auto &state = *this->state;
	for (Id index = 0; index < state.plan.resources.size(); ++index) {
		const Resource &resource = state.plan.resources[index];
		if (resource.name != "instance transforms")
			continue;
		if (resource.bytes != transforms.size_bytes())
			throw std::invalid_argument("Instance transform count changed");
		Storage &slot = state.storage[index];
		std::memcpy(slot.buffer.mapped, transforms.data(), transforms.size_bytes());
		check(vmaFlushAllocation(state.allocator, slot.buffer.memory, 0, VK_WHOLE_SIZE), "Flush object transforms");
		slot.previous = {VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT};
	}

	if (!state.instanceCount)
		return;
	if (transforms.size() != state.instanceCount)
		throw std::invalid_argument("Ray tracing instance count changed");
	auto *instances = static_cast<VkAccelerationStructureInstanceKHR *>(state.instanceInput.mapped);
	for (size_t index = 0; index < transforms.size(); ++index) {
		for (int row = 0; row < 3; ++row)
			for (int column = 0; column < 4; ++column)
				instances[index].transform.matrix[row][column] = transforms[index][column][row];
	}
	check(vmaFlushAllocation(state.allocator, state.instanceInput.memory, 0, VK_WHOLE_SIZE), "Flush ray tracing instances");
}

// 将当前实例姿态合入已有的顶层索引，所有物体内部的三角形索引可以继续使用
void Device::State::refitWorld()
{
	VkAccelerationStructureGeometryKHR geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
	geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
	geometry.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
	geometry.geometry.instances.data.deviceAddress = this->address(this->instanceInput.handle);

	VkAccelerationStructureBuildGeometryInfoKHR update{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
	update.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
	update.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
	update.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
	update.srcAccelerationStructure = this->acceleration.back().handle;
	update.dstAccelerationStructure = update.srcAccelerationStructure;
	update.scratchData.deviceAddress = this->address(this->updateScratch.handle);
	update.geometryCount = 1;
	update.pGeometries = &geometry;
	VkAccelerationStructureBuildRangeInfoKHR range{this->instanceCount};
	const VkAccelerationStructureBuildRangeInfoKHR *ranges = &range;
	auto build = reinterpret_cast<PFN_vkCmdBuildAccelerationStructuresKHR>(vkGetDeviceProcAddr(this->device, "vkCmdBuildAccelerationStructuresKHR"));
	build(this->command, 1, &update, &ranges);
	finishBuild(this->command);
}

// 把射线生成、最近命中和未命中三个程序编入管线，并按驱动对齐要求写入着色器表
void Device::State::makeTrace(Id index, const std::vector<VkPipelineShaderStageCreateInfo> &stages)
{
	auto create = reinterpret_cast<PFN_vkCreateRayTracingPipelinesKHR>(vkGetDeviceProcAddr(this->device, "vkCreateRayTracingPipelinesKHR"));
	auto getHandles = reinterpret_cast<PFN_vkGetRayTracingShaderGroupHandlesKHR>(vkGetDeviceProcAddr(this->device, "vkGetRayTracingShaderGroupHandlesKHR"));
	auto &pipeline = this->pipelines[index];
	std::array<VkRayTracingShaderGroupCreateInfoKHR, 3> groups{};
	for (auto &group : groups) {
		group.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
		group.generalShader = group.closestHitShader = group.anyHitShader = group.intersectionShader = VK_SHADER_UNUSED_KHR;
	}
	groups[0].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
	groups[0].generalShader = 0;
	groups[1].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
	groups[1].closestHitShader = 1;
	if (stages.size() == 4)
		groups[1].anyHitShader = 3;
	groups[2].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
	groups[2].generalShader = 2;
	VkRayTracingPipelineCreateInfoKHR info{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR};
	info.groupCount = uint32_t(groups.size());
	info.pGroups = groups.data();
	info.stageCount = uint32_t(stages.size());
	info.pStages = stages.data();
	info.maxPipelineRayRecursionDepth = 1;
	info.layout = pipeline.layout;
	check(create(this->device, {}, {}, 1, &info, nullptr, &pipeline.handle), "Create ray tracing pipeline");

	VkPhysicalDeviceRayTracingPipelinePropertiesKHR limits{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};
	VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &limits};
	vkGetPhysicalDeviceProperties2(this->physical, &properties);
	auto stride = alignSize(limits.shaderGroupHandleSize, limits.shaderGroupHandleAlignment);
	auto spacing = alignSize(stride, limits.shaderGroupBaseAlignment);
	pipeline.shaderTable = this->makeBuffer(spacing * 3, VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
											true, false, limits.shaderGroupBaseAlignment);
	std::vector<uint8_t> handles(3 * limits.shaderGroupHandleSize);
	check(getHandles(this->device, pipeline.handle, 0, 3, handles.size(), handles.data()), "Read shader group handles");
	auto base = this->address(pipeline.shaderTable.handle);
	// 发射命令按生成、未命中、命中的顺序接收三个区域
	constexpr unsigned regionOrder[]{0, 2, 1};
	for (unsigned group = 0; group < 3; ++group) {
		auto destination = static_cast<uint8_t *>(pipeline.shaderTable.mapped) + group * spacing;
		std::memcpy(destination, handles.data() + group * limits.shaderGroupHandleSize, limits.shaderGroupHandleSize);
		pipeline.regions[regionOrder[group]] = {base + group * spacing, stride, stride};
	}
	check(vmaFlushAllocation(this->allocator, pipeline.shaderTable.memory, 0, VK_WHOLE_SIZE), "Flush shader table");
}
} // namespace dragon

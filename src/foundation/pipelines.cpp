#include "backend.hpp"
#include <fstream>
#include <iostream>
#include <map>
#include <spirv_reflect.h>
#include <stdexcept>

namespace dragon {
namespace {
struct ShaderModules {
	VkDevice device;
	std::vector<VkShaderModule> handles;
	// 驱动完成管线创建后即可释放编译过程使用的着色器模块
	~ShaderModules()
	{
		for (auto module : this->handles)
			vkDestroyShaderModule(this->device, module, nullptr);
	}
};
struct Reflection {
	SpvReflectShaderModule module{};
	// 释放反射库解析 SPIR-V 指令时分配的数据
	~Reflection()
	{
		spvReflectDestroyShaderModule(&this->module);
	}
};
using Bindings = std::map<std::pair<int, int>, VkDescriptorSetLayoutBinding>;

// 按帧图中的资源和访问方式选择描述符类型，描述符告诉着色器如何找到这项资源
VkDescriptorType bindingType(const Resource &resource, Access access)
{
	if (access == Access::uniform)
		return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	if (access == Access::sample)
		return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	if (resource.kind == Kind::texture)
		return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
	if (resource.kind == Kind::acceleration)
		return VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
	return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
}

// 读取构建阶段生成的二进制着色器，SPIR-V 的每条指令由完整的四字节字组成
std::vector<uint32_t> loadShader(const std::filesystem::path &path)
{
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	auto size = file.tellg();
	if (size <= 0 || size % 4)
		throw std::runtime_error("Invalid shader: " + path.string());
	std::vector<uint32_t> code(size_t(size) / 4);
	file.seekg(0);
	if (!file.read(reinterpret_cast<char *>(code.data()), size))
		throw std::runtime_error("Cannot read shader: " + path.string());
	return code;
}

// 用编译产物中的组号、位置、类型和读写限制核对步骤声明，多个着色阶段可共用同一个绑定
VkShaderStageFlagBits inspectShader(const std::vector<uint32_t> &code, const Plan &plan, const Pass &pass, Bindings &bindings)
{
	Reflection reflection;
	if (spvReflectCreateShaderModule(code.size() * 4, code.data(), &reflection.module) != SPV_REFLECT_RESULT_SUCCESS)
		throw std::runtime_error("Invalid SPIR-V in " + pass.name);
	auto stage = static_cast<VkShaderStageFlagBits>(reflection.module.shader_stage);
	for (uint32_t index = 0; index < reflection.module.descriptor_binding_count; ++index) {
		const auto &entry = reflection.module.descriptor_bindings[index];
		const Use *declared = nullptr;
		for (const auto &use : pass.uses)
			if (use.set == int(entry.set) && use.binding == int(entry.binding)) {
				declared = &use;
				break;
			}
		std::string location = pass.name + " set " + std::to_string(entry.set) + " binding " + std::to_string(entry.binding);
		if (!declared)
			throw std::runtime_error("Undeclared shader input: " + location);
		auto type = bindingType(plan.resources[declared->id], declared->access);
		if (type != static_cast<VkDescriptorType>(entry.descriptor_type) || entry.count != 1)
			throw std::runtime_error("Shader descriptor type mismatch: " + location);
		if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER && entry.block.padded_size > plan.resources[declared->id].bytes)
			throw std::runtime_error("Uniform block exceeds its declared byte size: " + location);
		if ((entry.decoration_flags & SPV_REFLECT_DECORATION_NON_WRITABLE) && writes(declared->access))
			throw std::runtime_error("Read-only binding declared writable: " + location);
		if ((entry.decoration_flags & SPV_REFLECT_DECORATION_NON_READABLE) && !writes(declared->access))
			throw std::runtime_error("Write-only binding declared readable: " + location);
		auto &binding = bindings[{entry.set, entry.binding}];
		binding.binding = entry.binding;
		binding.descriptorType = type;
		binding.descriptorCount = 1;
		binding.stageFlags |= stage;
	}
	return stage;
}
// 读取一个步骤的所有着色程序并记录资源绑定，模块的生命期持续到驱动完成管线编译
std::vector<VkPipelineShaderStageCreateInfo> loadStages(const std::filesystem::path &directory, const Plan &plan,
														const Pass &pass, ShaderModules &modules, Bindings &bindings)
{
	std::vector<VkPipelineShaderStageCreateInfo> stages;
	for (const auto &name : pass.shaders) {
		auto code = loadShader(directory / (name + ".spv"));
		VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
		stage.stage = inspectShader(code, plan, pass, bindings);
		VkShaderModuleCreateInfo module{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
		module.codeSize = code.size() * 4;
		module.pCode = code.data();
		check(vkCreateShaderModule(modules.device, &module, nullptr, &stage.module), "Create shader module");
		modules.handles.push_back(stage.module);
		stage.pName = "main";
		stages.push_back(stage);
	}
	return stages;
}

// 按照编译后着色器给出的编号分配四组描述符，每个描述符记录着色器读取资源的位置
void allocateBindings(VkDevice device, VkDescriptorPool pool, const Bindings &bindings, Pipeline &pipeline)
{
	for (int group = 0; group < 4; ++group) {
		std::vector<VkDescriptorSetLayoutBinding> members;
		for (const auto &[location, binding] : bindings)
			if (location.first == group)
				members.push_back(binding);
		VkDescriptorSetLayoutCreateInfo layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
		layout.bindingCount = uint32_t(members.size());
		layout.pBindings = members.data();
		check(vkCreateDescriptorSetLayout(device, &layout, nullptr, &pipeline.layouts[group]), "Create descriptor layout");
	}
	VkDescriptorSetAllocateInfo allocation{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
	allocation.descriptorPool = pool;
	allocation.descriptorSetCount = 4;
	allocation.pSetLayouts = pipeline.layouts.data();
	check(vkAllocateDescriptorSets(device, &allocation, pipeline.sets.data()), "Allocate descriptor sets");
}
} // namespace

// 将实际图像视图、缓冲或场景光追索引写入该步骤对应的描述符
void Device::State::writeBinding(Pipeline &pipeline, Use use)
{
	auto &storage = this->storage[use.id];
	auto &resource = this->plan.resources[use.id];
	VkWriteDescriptorSet update{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
	update.dstSet = pipeline.sets[use.set];
	update.dstBinding = use.binding;
	update.descriptorCount = 1;
	update.descriptorType = bindingType(resource, use.access);
	VkDescriptorBufferInfo buffer{storage.buffer.handle, 0, VK_WHOLE_SIZE};
	VkDescriptorImageInfo image{};
	VkWriteDescriptorSetAccelerationStructureKHR acceleration{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
	if (resource.kind == Kind::acceleration) {
		acceleration.accelerationStructureCount = 1;
		acceleration.pAccelerationStructures = &this->acceleration.back().handle;
		update.pNext = &acceleration;
	}
	else if (resource.kind == Kind::texture) {
		image.imageView = storage.view;
		image.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
		if (use.access == Access::sample) {
			image.sampler = this->sampler;
			image.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		}
		update.pImageInfo = &image;
	}
	else
		update.pBufferInfo = &buffer;
	vkUpdateDescriptorSets(this->device, 1, &update, 0, nullptr);
}

// 将着色器、资源绑定和执行方式组合为一个可以提交给显卡的步骤
void Device::State::makePipeline(Id index)
{
	const auto &pass = this->plan.passes[index];
	auto &pipeline = this->pipelines[index];
	ShaderModules modules{this->device};
	Bindings bindings;
	auto stages = loadStages(this->shaderDirectory, this->plan, pass, modules, bindings);
	allocateBindings(this->device, this->descriptors, bindings, pipeline);

	for (const auto &use : pass.uses) {
		if (use.set < 0)
			continue;
		if (!bindings.contains({use.set, use.binding}))
			throw std::runtime_error("Unused declaration: " + pass.name + " set " + std::to_string(use.set) + " binding " + std::to_string(use.binding));
		this->writeBinding(pipeline, use);
	}

	VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
	layout.setLayoutCount = 4;
	layout.pSetLayouts = pipeline.layouts.data();
	check(vkCreatePipelineLayout(this->device, &layout, nullptr, &pipeline.layout), "Create pipeline layout");
	if (pass.job == Job::raster)
		this->makeRaster(index, stages);
	else if (pass.job == Job::trace)
		this->makeTrace(index, stages);
	else {
		VkComputePipelineCreateInfo compute{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
		compute.stage = stages.at(0);
		compute.layout = pipeline.layout;
		check(vkCreateComputePipelines(this->device, {}, 1, &compute, nullptr, &pipeline.handle), "Create compute pipeline");
	}
}

// 建立动态渲染的三角形管线，顶点程序按顶点编号从场景缓冲读取坐标
void Device::State::makeRaster(Id index, const std::vector<VkPipelineShaderStageCreateInfo> &stages)
{
	VkFormat color = VK_FORMAT_UNDEFINED;
	VkPipelineRenderingCreateInfo targets{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
	for (const Use &use : this->plan.passes[index].uses) {
		auto format = pixelFormat(this->plan.resources[use.id].format);
		if (use.access == Access::depth)
			targets.depthAttachmentFormat = format;
		if (use.access == Access::color) {
			color = format;
			targets.colorAttachmentCount = 1;
			targets.pColorAttachmentFormats = &color;
		}
	}
	VkPipelineVertexInputStateCreateInfo vertices{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
	VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
	assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
	VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
	viewport.viewportCount = viewport.scissorCount = 1;
	VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
	raster.lineWidth = 1;
	VkPipelineMultisampleStateCreateInfo samples{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
	samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
	VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
	depth.depthTestEnable = depth.depthWriteEnable = targets.depthAttachmentFormat != VK_FORMAT_UNDEFINED;
	depth.depthCompareOp = VK_COMPARE_OP_LESS;
	VkPipelineColorBlendAttachmentState write{};
	write.colorWriteMask = VK_COLOR_COMPONENT_R_BIT;
	if (this->plan.passes[index].additiveColor) {
		write.colorWriteMask |= VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
		write.blendEnable = VK_TRUE;
		write.srcColorBlendFactor = write.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
		write.srcAlphaBlendFactor = write.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
	}
	VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
	blend.attachmentCount = targets.colorAttachmentCount;
	blend.pAttachments = &write;
	VkDynamicState states[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
	VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
	dynamic.dynamicStateCount = 2;
	dynamic.pDynamicStates = states;
	VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &targets};
	info.stageCount = uint32_t(stages.size());
	info.pStages = stages.data();
	info.pVertexInputState = &vertices;
	info.pInputAssemblyState = &assembly;
	info.pViewportState = &viewport;
	info.pRasterizationState = &raster;
	info.pMultisampleState = &samples;
	info.pDepthStencilState = &depth;
	info.pColorBlendState = &blend;
	info.pDynamicState = &dynamic;
	info.layout = this->pipelines[index].layout;
	check(vkCreateGraphicsPipelines(this->device, {}, 1, &info, nullptr, &this->pipelines[index].handle), "Create raster pipeline");
}
} // namespace dragon

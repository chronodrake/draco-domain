#include "backend.hpp"
#include <imgui.h>
#include <imgui_impl_vulkan.h>
#include <stdexcept>

namespace dragon {
// 为当前交换链格式创建界面绘制管线，在渲染线程上完成字体纹理上传
void Device::State::openOverlay()
{
	if (!this->overlay)
		return;
	std::lock_guard lock(this->overlay->mutex);
	ImGui_ImplVulkan_InitInfo info{};
	info.ApiVersion = VK_API_VERSION_1_3;
	info.Instance = this->instance;
	info.PhysicalDevice = this->physical;
	info.Device = this->device;
	info.QueueFamily = this->family;
	info.Queue = this->queue;
	info.MinImageCount = 2;
	info.ImageCount = unsigned(this->swapImages.size());
	info.DescriptorPoolSize = 16;
	info.UseDynamicRendering = true;
	info.PipelineRenderingCreateInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
	info.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
	info.PipelineRenderingCreateInfo.pColorAttachmentFormats = &this->swapFormat;
	if (!ImGui_ImplVulkan_Init(&info))
		throw std::runtime_error("Cannot initialize viewer overlay");
	this->overlay->deviceReady = true;
	if (!ImGui_ImplVulkan_CreateFontsTexture())
		throw std::runtime_error("Cannot upload viewer font");
}

// 登记预览纹理的采样句柄，主线程只保存界面库可识别的编号和像素尺寸
void Device::State::openPreview(Id index)
{
	if (!this->overlay)
		return;
	std::lock_guard lock(this->overlay->mutex);
	auto descriptor = ImGui_ImplVulkan_AddTexture(this->sampler, this->storage[index].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	if (!descriptor)
		throw std::runtime_error("Cannot register preview texture");
	unsigned divisor = this->plan.resources[index].divisor;
	this->overlay->preview = reinterpret_cast<uintptr_t>(descriptor);
	this->overlay->previewWidth = (this->size.width + divisor - 1) / divisor;
	this->overlay->previewHeight = (this->size.height + divisor - 1) / divisor;
}

// 收回旧预览的界面编号，下一帧主线程会依据新尺寸重新生成控件
void Device::State::closePreview()
{
	if (!this->overlay)
		return;
	std::lock_guard lock(this->overlay->mutex);
	if (this->overlay->preview) {
		ImGui_ImplVulkan_RemoveTexture(reinterpret_cast<VkDescriptorSet>(this->overlay->preview));
		this->overlay->preview = 0;
		this->overlay->hasDrawData = false;
	}
}

// 在设备空闲时释放界面管线，通知主线程等待下一次交换链准备完成
void Device::State::closeOverlay()
{
	this->closePreview();
	if (!this->overlay)
		return;
	std::lock_guard lock(this->overlay->mutex);
	if (this->overlay->deviceReady)
		ImGui_ImplVulkan_Shutdown();
	this->overlay->deviceReady = false;
	this->overlay->hasDrawData = false;
}

// 在保留场景背景的颜色附件上绘制最新一份界面数据，截图步骤在此之前完成
void Device::State::drawOverlay(VkImageView view)
{
	if (!this->overlay)
		return;
	std::lock_guard lock(this->overlay->mutex);
	if (!this->overlay->hasDrawData)
		return;
	VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
	color.imageView = view;
	color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
	color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	VkRenderingInfo render{VK_STRUCTURE_TYPE_RENDERING_INFO};
	render.renderArea.extent = {this->size.width, this->size.height};
	render.layerCount = 1;
	render.colorAttachmentCount = 1;
	render.pColorAttachments = &color;
	vkCmdBeginRendering(this->command, &render);
	ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), this->command);
	vkCmdEndRendering(this->command);
}
} // namespace dragon

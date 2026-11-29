#include "backend.hpp"
#include <algorithm>
#include <stdexcept>

namespace dragon {
// 释放窗口系统分配的交换链以及每张交换链图像对应的呈现信号量
void Device::State::clearSwapchain()
{
	for (auto semaphore : this->readyToPresent)
		vkDestroySemaphore(this->device, semaphore, nullptr);
	this->readyToPresent.clear();
	this->closeOverlay();
	for (auto view : this->swapViews)
		vkDestroyImageView(this->device, view, nullptr);
	this->swapViews.clear();
	this->swapImages.clear();
	if (this->swapchain)
		vkDestroySwapchainKHR(this->device, this->swapchain, nullptr);
	this->swapchain = {};
}

// 查询窗口实际支持的尺寸和颜色格式，离屏渲染直接使用请求的尺寸
Extent Device::State::resize(Extent requested)
{
	if (!requested.width || !requested.height)
		throw std::invalid_argument("Render extent must be positive");
	if (requested.width > this->properties.limits.maxImageDimension2D || requested.height > this->properties.limits.maxImageDimension2D)
		throw std::invalid_argument("Render extent exceeds device limits");
	this->size = requested;
	if (!this->surface)
		return this->size;
	check(vkDeviceWaitIdle(this->device), "Wait for resize");
	this->clearSwapchain();

	VkSurfaceCapabilitiesKHR limits;
	check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(this->physical, this->surface, &limits), "Query surface limits");
	uint32_t count = 0;
	check(vkGetPhysicalDeviceSurfaceFormatsKHR(this->physical, this->surface, &count, nullptr), "Count surface formats");
	std::vector<VkSurfaceFormatKHR> formats(count);
	check(vkGetPhysicalDeviceSurfaceFormatsKHR(this->physical, this->surface, &count, formats.data()), "List surface formats");

	// 最终颜色已经过显示编码，使用线性归一化交换链可以避免再做一次颜色编码
	VkSurfaceFormatKHR selected{};
	for (auto format : formats) {
		if ((format.format == VK_FORMAT_B8G8R8A8_UNORM || format.format == VK_FORMAT_R8G8B8A8_UNORM) &&
			format.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
			selected = format;
			break;
		}
	}
	if (selected.format == VK_FORMAT_UNDEFINED || !(limits.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT))
		throw std::runtime_error("Surface does not support an 8-bit UNORM blit destination");
	VkExtent2D extent = limits.currentExtent;
	if (extent.width == UINT32_MAX) {
		extent.width = std::clamp(requested.width, limits.minImageExtent.width, limits.maxImageExtent.width);
		extent.height = std::clamp(requested.height, limits.minImageExtent.height, limits.maxImageExtent.height);
	}
	VkSwapchainCreateInfoKHR info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
	info.surface = this->surface;
	info.minImageCount = limits.minImageCount + 1;
	if (limits.maxImageCount)
		info.minImageCount = std::min(info.minImageCount, limits.maxImageCount);
	info.imageFormat = selected.format;
	info.imageColorSpace = selected.colorSpace;
	info.imageExtent = extent;
	info.imageArrayLayers = 1;
	info.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
	info.preTransform = limits.currentTransform;
	info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
	info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
	info.clipped = VK_TRUE;
	check(vkCreateSwapchainKHR(this->device, &info, nullptr, &this->swapchain), "Create swapchain");
	this->swapFormat = selected.format;
	this->size = {extent.width, extent.height};
	check(vkGetSwapchainImagesKHR(this->device, this->swapchain, &count, nullptr), "Count swapchain images");
	this->swapImages.resize(count);
	check(vkGetSwapchainImagesKHR(this->device, this->swapchain, &count, this->swapImages.data()), "List swapchain images");
	this->swapViews.resize(count);
	for (size_t index = 0; index < count; ++index) {
		VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
		view.image = this->swapImages[index];
		view.viewType = VK_IMAGE_VIEW_TYPE_2D;
		view.format = this->swapFormat;
		view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
		check(vkCreateImageView(this->device, &view, nullptr, &this->swapViews[index]), "Create presentation view");
	}
	this->openOverlay();
	this->readyToPresent.resize(count);
	VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
	for (auto &ready : this->readyToPresent)
		check(vkCreateSemaphore(this->device, &semaphore, nullptr, &ready), "Create presentation semaphore");
	return this->size;
}
} // namespace dragon

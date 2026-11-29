#include "application.hpp"
#include <SDL3/SDL.h>
#include <algorithm>
#include <imgui.h>
#include <imgui_impl_sdl3.h>
#include <thread>

namespace dragon {
// 将窗口事件转换为相机和显示参数变更，拖动旋转相机，滚轮调整观察距离
void updateWindow(SDL_Window *window, WindowState &shared, const SDL_Event &event)
{
	std::lock_guard lock(shared.mutex);
	auto &view = shared.view;
	switch (event.type) {
		case SDL_EVENT_QUIT:
		case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
			shared.stop = true;
			break;
		case SDL_EVENT_WINDOW_MINIMIZED:
			view.size = {};
			break;
		case SDL_EVENT_WINDOW_RESTORED:
		case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED: {
			int width = 0, height = 0;
			SDL_GetWindowSizeInPixels(window, &width, &height);
			view.size = {unsigned(width), unsigned(height)};
			break;
		}
		case SDL_EVENT_DROP_FILE:
			if (event.drop.data) {
				auto path = std::filesystem::u8path(event.drop.data);
				if (SDL_GetModState() & SDL_KMOD_SHIFT)
					view.modelPath = path;
				else
					view.scenePath = path;
				++view.assetRevision;
			}
			break;
		case SDL_EVENT_MOUSE_MOTION:
			if (event.motion.state & SDL_BUTTON_LMASK) {
				view.yaw -= event.motion.xrel * .008f;
				view.pitch = std::clamp(view.pitch + event.motion.yrel * .008f, -1.45f, 1.45f);
			}
			break;
		case SDL_EVENT_MOUSE_WHEEL:
			view.zoom = std::clamp(view.zoom - event.wheel.y * .15f, .35f, 8.f);
			break;
		case SDL_EVENT_KEY_DOWN:
			if (event.key.key == SDLK_F5)
				++view.assetRevision;
			if (event.key.key == SDLK_ESCAPE)
				shared.stop = true;
			if (event.key.key == SDLK_F1 && !event.key.repeat)
				shared.panelVisible = !shared.panelVisible;
			if (event.key.key == SDLK_HOME) {
				view.yaw = initialYaw;
				view.pitch = initialPitch;
				view.zoom = initialZoom;
			}
			if (event.key.key == SDLK_1)
				view.mode = Mode::raster;
			if (event.key.key == SDLK_2)
				view.mode = Mode::hybrid;
			if (event.key.key == SDLK_3)
				view.mode = Mode::path;
			if (event.key.key == SDLK_N)
				view.debug = (view.debug + 1) % 3;
			break;
	}
}

// 在线程边界保存异常，主线程收回渲染线程后将诊断报告给调用者
void renderWorker(const Options &options, SDL_Window *window, WindowState &shared)
{
	try {
		runRenderer(options, window, shared);
	}
	catch (...) {
		shared.failure = std::current_exception();
	}
	shared.stop = true;
}

// 根据窗口缩放设定文字尺寸，优先加载 Windows 的中文字体以显示用户场景中的物体名称
void setupFont(SDL_Window *window)
{
	const float scale = std::clamp(SDL_GetWindowDisplayScale(window), 1.f, 2.f);
	ImGui::GetStyle().ScaleAllSizes(scale);
	ImFontAtlas *atlas = ImGui::GetIO().Fonts;
	const wchar_t *windows = _wgetenv(L"WINDIR");
	if (windows) {
		auto path = std::filesystem::path(windows) / L"Fonts/msyh.ttc";
		if (std::filesystem::is_regular_file(path)) {
			auto encoded = path.u8string();
			std::string filename(encoded.begin(), encoded.end());
			if (atlas->AddFontFromFileTTF(filename.c_str(), 16.f * scale, nullptr, atlas->GetGlyphRangesChineseFull()))
				return;
		}
	}
	ImFontConfig font;
	font.SizePixels = 16.f * scale;
	atlas->AddFontDefault(&font);
}

// 初始化窗口和输入，离屏模式直接执行同一套场景与帧图流程
void runApplication(const Options &options)
{
	WindowState shared;
	shared.panelVisible = !options.hidePanel;
	shared.view.scenePath = options.scene;
	shared.view.modelPath = options.model;
	shared.view.preview = options.preview;
	shared.view.size = options.size;
	shared.view.mode = options.mode;
	shared.view.parameters = options.parameters;
	shared.view.temporal = options.temporal;
	shared.snapshots.publish(shared.view);
	if (options.headless) {
		runRenderer(options, nullptr, shared);
		return;
	}
	if (!SDL_Init(SDL_INIT_VIDEO))
		throw std::runtime_error(SDL_GetError());
	SDL_Window *window = SDL_CreateWindow("Dragon | 1 Raster   2 Hybrid   3 Path", options.size.width, options.size.height,
										  SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY);
	if (!window) {
		std::string error = SDL_GetError();
		SDL_Quit();
		throw std::runtime_error(error);
	}
	ImGui::CreateContext();
	setupFont(window);
	ImGui::GetIO().IniFilename = nullptr;
	if (!ImGui_ImplSDL3_InitForVulkan(window)) {
		ImGui::DestroyContext();
		SDL_DestroyWindow(window);
		SDL_Quit();
		throw std::runtime_error("Cannot initialize viewer input");
	}
	std::jthread renderer(renderWorker, std::cref(options), window, std::ref(shared));
	while (!shared.stop) {
		SDL_Event event;
		if (SDL_WaitEventTimeout(&event, 12)) {
			do {
				bool consumed = false;
				{
					std::lock_guard lock(shared.overlay.mutex);
					ImGui_ImplSDL3_ProcessEvent(&event);
					const auto &input = ImGui::GetIO();
					consumed = (input.WantCaptureMouse && (event.type == SDL_EVENT_MOUSE_MOTION || event.type == SDL_EVENT_MOUSE_WHEEL)) || (input.WantCaptureKeyboard && event.type == SDL_EVENT_KEY_DOWN);
				}
				if (!consumed)
					updateWindow(window, shared, event);
			} while (SDL_PollEvent(&event));
		}
		updatePanel(shared);
		shared.snapshots.publish(shared.view);
	}
	renderer.join();
	ImGui_ImplSDL3_Shutdown();
	ImGui::DestroyContext();
	SDL_DestroyWindow(window);
	SDL_Quit();
	if (shared.failure)
		std::rethrow_exception(shared.failure);
}
} // namespace dragon

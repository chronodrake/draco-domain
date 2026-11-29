#pragma once
#include "techniques/recipe.hpp"
#include <atomic>
#include <array>
#include <exception>
#include <mutex>

namespace dragon {
struct Options {
	std::filesystem::path scene, model, programs, output, report, graph;
	Extent size{1280, 720};
	Mode mode = Mode::raster;
	std::string inference = "shader";
	std::string preview;
	unsigned frames = 0, samples = 1, seed = 1, workers = 12, drawBatch = UINT32_MAX;
	Parameters parameters;
	bool fullDetail = false;
	bool hidePanel = false;
	bool headless = false, validate = false, temporal = true, asyncCompute = true;
};
struct View {
	std::filesystem::path scenePath, modelPath;
	unsigned assetRevision = 0;
	std::string preview;
	Extent size{};
	float yaw = initialYaw, pitch = initialPitch, zoom = initialZoom;
	Mode mode = Mode::raster;
	uint32_t debug = 0;
	Parameters parameters;
	bool temporal = true;
	// 比较帧参数，在相机或光照发生变化时重新开始图像累积
	bool operator==(const View &) const = default;
};
// 主线程发布完整的相机和参数副本，渲染线程只在帧边界读取最近发布的一份
class ViewSnapshots {
  public:
	// 轮换三个存储位置，相同参数连续发布时沿用上一份内容
	void publish(const View &view)
	{
		std::lock_guard lock(this->mutex);
		if (view == this->slots[this->latest])
			return;
		this->latest = (this->latest + 1) % this->slots.size();
		this->slots[this->latest] = view;
	}

	// 复制当前快照后释放互斥锁，让主线程在显卡绘制期间继续处理输入
	View read() const
	{
		std::lock_guard lock(this->mutex);
		return this->slots[this->latest];
	}

  private:
	mutable std::mutex mutex;
	std::array<View, 3> slots;
	size_t latest = 0;
};

struct WindowState {
	bool panelVisible = true;
	ViewSnapshots snapshots;
	std::mutex mutex;
	View view;
	OverlayState overlay;
	std::vector<Sample> times;
	std::vector<std::string> passes, resources, objects, textures;
	unsigned triangles = 0, clusters = 0;
	std::string gpu, assetMessage;
	std::atomic_bool stop = false;
	std::exception_ptr failure;
};

// 输出命令行参数和窗口快捷键
void showHelp();

// 读取启动选项，解析失败时报告具体参数
Options readOptions(int count, wchar_t **arguments);

// 用给定场景和帧设置驱动设备，离屏与窗口模式共用该入口
void runRenderer(const Options &options, SDL_Window *window, WindowState &shared);

// 建立所需的窗口和线程，并在退出时释放应用层资源
void runApplication(const Options &options);

// 在主线程生成参数、帧图和耗时面板，把绘制数据发布给渲染线程
void updatePanel(WindowState &shared);
} // namespace dragon

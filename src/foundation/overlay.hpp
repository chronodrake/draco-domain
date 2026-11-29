#pragma once
#include <mutex>
#include <cstdint>

namespace dragon {
// 主线程生成控件并处理输入，渲染线程只在互斥锁保护下读取最近一次完成的界面顶点
struct OverlayState {
	std::mutex mutex;
	uintptr_t preview = 0;
	unsigned previewWidth = 0, previewHeight = 0;
	bool deviceReady = false;
	bool hasDrawData = false;
};
} // namespace dragon

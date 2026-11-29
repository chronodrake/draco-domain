#pragma once
#include <array>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>
#include <vulkan/vulkan.h>

namespace dragon {
// 工作线程读取同一份绘制参数，各自仅录制一段连续的间接绘制命令
struct DrawBatch {
	VkPipeline pipeline;
	VkPipelineLayout layout;
	std::array<VkDescriptorSet, 4> sets;
	VkBuffer indirect;
	VkExtent2D extent;
	VkFormat color, depth;
	unsigned count, limit, pass;
};
struct RecordingTime {
	double record, merge;
};
class Recorders {
  public:
	// 保存设备和队列族，命令池和线程由 start 分步创建
	Recorders(VkDevice device, uint32_t family);
	// 通知空闲线程退出，在所有线程结束后销毁各自的命令池
	~Recorders();
	// 为每个工作线程建立独立的命令池，为各个步骤预留可重复使用的辅助命令缓冲
	void start(unsigned workers, unsigned passCount);
	// 按编号将绘制范围均分给线程，等待录制结束并按原顺序执行命令段
	RecordingTime execute(VkCommandBuffer primary, const DrawBatch &batch);

  private:
	struct Worker {
		VkCommandPool pool{};
		std::vector<VkCommandBuffer> commands;
		std::thread thread;
		std::exception_ptr failure;
	};
	// 等待新的绘制批次，记录分配给当前线程的范围并报告完成
	void run(unsigned index);
	// 在独立命令缓冲中绑定同一套绘制状态并录制连续的一段绘制调用
	void record(unsigned index, const DrawBatch &work, unsigned active);
	VkDevice device;
	uint32_t family;
	std::vector<Worker> workers;
	std::mutex mutex;
	std::condition_variable available, finished;
	DrawBatch batch{};
	uint64_t generation = 0;
	unsigned active = 0, remaining = 0;
	bool closing = false;
};
} // namespace dragon

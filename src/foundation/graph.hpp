#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace dragon {
// 帧图使用从零开始的资源和步骤编号，技术模块通过这些编号连接输入与输出
using Id = uint32_t;

// 张量保存神经网络的多维数组，加速结构保存射线寻找三角形时使用的空间索引
enum class Kind {
	buffer,
	texture,
	tensor,
	acceleration,
	swap,
};

// 图像格式决定像素存放的内容，例如深度、三角形编号或高动态范围颜色
enum class Format {
	tileDepth,
	none,
	id,
	depth,
	hdr,
	rgba,
};

// 记录一个步骤如何使用资源，执行器用这个信息安排同步和图像布局切换
enum class Access {
	colorUpdate,
	uniform,
	sample,
	shaderRead,
	shaderWrite,
	shaderUpdate,
	vertexRead,
	indirect,
	color,
	depth,
	copySource,
	copyDestination,
	hostRead,
	present,
	accelerationRead,
	accelerationWrite,
};

// 步骤类型决定显卡需要执行绘制、计算、光追、数据复制或窗口呈现
enum class Job {
	drawStatistics,
	updateInstances,
	overlay,
	compute,
	raster,
	trace,
	blit,
	capture,
	present,
};

// 描述供渲染步骤读写的一项数据，导入资源已有内容，历史资源的内容可供下一帧使用
struct Resource {
	std::string name;
	Kind kind;
	Format format = Format::none;
	size_t bytes = 0;
	bool imported = false;
	bool history = false;
	unsigned divisor = 1;
};

// 说明一个步骤如何访问资源，set 和 binding 对应着色器查找资源时使用的组号和位置
struct Use {
	Id id;
	Access access;
	int set = -1;
	int binding = -1;
};

// 一个步骤代表一次相对独立的工作，uses 指明输入和输出，after 指明额外的前置步骤
struct Pass {
	std::string name;
	Job job;
	std::vector<Use> uses;
	std::vector<std::string> shaders;
	uint32_t count = 0;
	bool keep = false;
	std::vector<Id> after;
	bool independentCompute = false;
	bool additiveColor = false;
	unsigned pixelsPerGroup = 8;
	unsigned groupsY = 1, groupsZ = 1;
};
struct Step {
	Id pass;
	std::vector<Use> transitions;
};
struct Life {
	int first = -1;
	int last = -1;
};
struct Plan {
	std::vector<Resource> resources;
	std::vector<Pass> passes;
	std::vector<Step> steps;
	std::vector<Life> lives;
	// 每个编号指向实际分配图像的资源，使用期互不相交的临时纹理可以共用同一张图
	std::vector<Id> textureOwners;
	std::vector<std::vector<Id>> parents;

	// 将当前执行计划转成可由 Graphviz 绘制的有向图文本
	std::string dot() const;
};
class FrameGraph {
  public:
	// 登记资源并返回编号，名称须在本帧内唯一
	Id resource(Resource description);

	// 登记一个渲染步骤并返回编号，名称须在本帧内唯一
	Id pass(Pass description);

	// 在本帧已登记的纹理中按名称查找，供查看器选择实际存在的中间图像
	std::optional<Id> findTexture(const std::string &name) const;

	// 读取资源格式和尺寸比例，用于选择兼容的纹理采样方式
	const Resource &describe(Id id) const;

	// 从目标资源向前寻找依赖，并计算各步骤的执行顺序和资源使用区间
	Plan compile(const std::vector<Id> &outputs) const;

  private:
	std::vector<Resource> resources;
	std::vector<Pass> passes;
};

// 判断指定的访问方式是否会改变资源的内容
bool writes(Access access);
} // namespace dragon

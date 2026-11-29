#pragma once
#include "data/scene.hpp"
#include "foundation/device.hpp"
namespace dragon {
enum class Mode { raster,
				  hybrid,
				  path,
};
struct Settings {
	Mode mode = Mode::raster;
	bool volume = true;
	bool temporal = true;
	std::string inference = "shader";
	std::string preview;
};
struct Recipe {
	Plan plan;
	Upload upload;
};

// 选择渲染步骤并编排执行顺序，返回设备所需的资源上传清单和执行计划
Recipe compose(const Scene &scene, Extent size, const Settings &settings, bool window);
} // namespace dragon

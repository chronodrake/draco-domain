#pragma once
#include "scene.hpp"

namespace dragon {
// 将渲染所需的静态几何、材质和像素写入资源包，返回已写入或内容相同的状态
bool writePackage(const Scene &scene, const std::filesystem::path &output);

// 检查资源包的版本、分段长度和校验值后，直接恢复已经分块的场景数据
Scene readPackage(const std::filesystem::path &path);
} // namespace dragon

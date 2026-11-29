#pragma once
#include "scene.hpp"

namespace dragon {
// 网格导入时保留共享顶点，每三个编号组成一个三角形
struct Shape {
	std::vector<Vertex> vertices;
	std::vector<unsigned> indices;
};

// 将三角形分块，并把绘制所需的顶点和材质编号追加到场景
void appendMesh(Scene &scene, const Shape &shape, unsigned material);

// 构建表面光滑的球体，半径和中心坐标使用相同的场景单位
Shape makeSphere(glm::vec3 center, float radius);

// 构建轴对齐的长方体，halfSize 表示中心到每个面的距离
Shape makeBox(glm::vec3 center, glm::vec3 halfSize);

// 读取 glTF 或 GLB 场景，将场景树内的网格变换到世界坐标后追加到场景
void loadGltf(Scene &scene, const std::filesystem::path &path);
} // namespace dragon

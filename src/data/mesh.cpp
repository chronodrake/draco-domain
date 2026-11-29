#include "mesh.hpp"
#include <cmath>
#include <glm/gtc/constants.hpp>
#include <meshoptimizer.h>
#include <stdexcept>

namespace dragon {
namespace {
// 将网格拆成可独立绘制的小块，并为每块保存包围球以便判断它是否落在相机视野内
void appendClusters(Scene &scene, const Shape &shape, const std::vector<unsigned> &indices, unsigned material, glm::vec4 objectSphere, unsigned level)
{
	const auto maxClusters = meshopt_buildMeshletsBound(indices.size(), 64, 124);
	std::vector<meshopt_Meshlet> clusters(maxClusters);
	std::vector<unsigned> vertexIndices(indices.size());
	std::vector<unsigned char> triangleCorners(indices.size() + maxClusters * 3);

	// 每个小块最多包含 64 个顶点和 124 个三角形，三角形的三个角使用块内编号
	auto clusterCount = meshopt_buildMeshlets(clusters.data(), vertexIndices.data(), triangleCorners.data(), indices.data(), indices.size(), &shape.vertices.front().position.x, shape.vertices.size(), sizeof(Vertex), 64, 124, 0.0f);

	for (size_t clusterIndex = 0; clusterIndex < clusterCount; ++clusterIndex) {
		auto cluster = clusters[clusterIndex];
		auto bounds = meshopt_computeMeshletBounds(vertexIndices.data() + cluster.vertex_offset, triangleCorners.data() + cluster.triangle_offset, cluster.triangle_count, &shape.vertices.front().position.x, shape.vertices.size(), sizeof(Vertex));
		scene.clusters.push_back({{bounds.center[0], bounds.center[1], bounds.center[2], bounds.radius}, {unsigned(scene.vertices.size()), cluster.triangle_count * 3, material, level}, objectSphere});

		// 展开块内编号，让相邻三个顶点恰好组成一个三角形
		for (unsigned cornerIndex = 0; cornerIndex < cluster.triangle_count * 3; ++cornerIndex) {
			auto vertex = shape.vertices[vertexIndices[cluster.vertex_offset + triangleCorners[cluster.triangle_offset + cornerIndex]]];
			vertex.normal.w = float(material);
			scene.vertices.push_back(vertex);
		}
	}
}

// 计算整个物体的包围球，所有精度等级使用同一个屏幕尺寸来选择绘制版本
glm::vec4 objectBounds(const Shape &shape)
{
	glm::vec3 minimum(shape.vertices.front().position), maximum = minimum;
	for (const auto &vertex : shape.vertices) {
		minimum = glm::min(minimum, glm::vec3(vertex.position));
		maximum = glm::max(maximum, glm::vec3(vertex.position));
	}
	return glm::vec4((minimum + maximum) * .5f, glm::length(maximum - minimum) * .5f);
}
} // namespace

// 记录完整网格供光追和阴影使用，并为细分较多的物体准备远距离绘制版本
void appendMesh(Scene &scene, const Shape &shape, unsigned material)
{
	if (shape.indices.empty() || shape.indices.size() % 3)
		throw std::runtime_error("Expected triangle mesh");
	for (auto index : shape.indices)
		if (index >= shape.vertices.size())
			throw std::runtime_error("Vertex index out of range");

	auto bounds = objectBounds(shape);
	std::vector<unsigned> coarse;
	if (shape.indices.size() >= 3 * 124) {
		coarse.resize(shape.indices.size());
		size_t count = meshopt_simplify(coarse.data(), shape.indices.data(), shape.indices.size(),
										&shape.vertices.front().position.x, shape.vertices.size(), sizeof(Vertex), shape.indices.size() / 4, .08f, 0, nullptr);
		if (count < shape.indices.size())
			coarse.resize(count);
		else
			coarse.clear();
	}

	unsigned first = unsigned(scene.vertices.size());
	// 等级零始终可用，等级一和二分别用于近处和远处
	appendClusters(scene, shape, shape.indices, material, bounds, coarse.empty() ? 0 : 1);
	unsigned count = unsigned(scene.vertices.size()) - first;
	scene.meshes.push_back({first, count});
	scene.shadowDraws.push_back({count, 1, first, 0});
	scene.fullTriangles += count / 3;
	if (!coarse.empty())
		appendClusters(scene, shape, coarse, material, bounds, 2);
}

// 按经纬线生成球面顶点和三角形，两极只保留有面积的三角形
Shape makeSphere(glm::vec3 center, float radius)
{
	Shape shape;
	constexpr unsigned rings = 32, sides = 64;
	for (unsigned y = 0; y <= rings; ++y)
		for (unsigned x = 0; x <= sides; ++x) {
			float latitude = glm::pi<float>() * y / rings, longitude = glm::two_pi<float>() * x / sides;
			glm::vec3 normal{sin(latitude) * cos(longitude), cos(latitude), sin(latitude) * sin(longitude)};
			shape.vertices.push_back({glm::vec4(center + normal * radius, 1), glm::vec4(normal, 0)});
		}
	for (unsigned y = 0; y < rings; ++y)
		for (unsigned x = 0; x < sides; ++x) {
			unsigned upperLeft = y * (sides + 1) + x, lowerLeft = upperLeft + sides + 1;
			if (y > 0)
				shape.indices.insert(shape.indices.end(), {upperLeft, upperLeft + 1, lowerLeft});
			if (y + 1 < rings)
				shape.indices.insert(shape.indices.end(), {upperLeft + 1, lowerLeft + 1, lowerLeft});
		}
	return shape;
}

// 由中心和三个方向的半边长生成长方体，六个面分别保存各自的朝外法线
Shape makeBox(glm::vec3 center, glm::vec3 halfSize)
{
	Shape shape;
	for (int axis = 0; axis < 3; ++axis)
		for (float sign : {-1.f, 1.f}) {
			glm::vec3 normal(0), horizontal(0), vertical(0);
			normal[axis] = sign;
			horizontal[(axis + 1) % 3] = 1;
			vertical = glm::cross(normal, horizontal);
			auto firstVertex = unsigned(shape.vertices.size());
			for (auto corner : {normal - horizontal - vertical, normal + horizontal - vertical, normal + horizontal + vertical, normal - horizontal + vertical})
				shape.vertices.push_back({glm::vec4(center + corner * halfSize, 1), glm::vec4(normal, 0)});
			for (unsigned cornerIndex : {0, 1, 2, 0, 2, 3})
				shape.indices.push_back(firstVertex + cornerIndex);
		}
	return shape;
}

} // namespace dragon

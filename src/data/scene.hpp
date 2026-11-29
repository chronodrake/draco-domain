#pragma once
#include "parameters.hpp"
#include <filesystem>
#include <glm/glm.hpp>
#include <string>
#include <vector>
namespace dragon {

// 顶点保存世界坐标和表面法线，法线的第四个分量用来存放材质编号
struct Vertex {
	glm::vec4 position, normal;
	glm::vec4 coordinates{};
};

// 网格块将相邻三角形组织成一次绘制，sphere 保存包围球的中心和半径
struct Cluster {
	glm::vec4 sphere;
	glm::uvec4 draw;
	glm::vec4 objectSphere;
};

// 纹理引用指出像素在公共缓冲中的起点、尺寸、纹理坐标组及边缘采样方式
struct TextureRef {
	uint32_t start = 0, width = 0, height = 0, coordinateSet = 0;
	uint32_t wrapU = 0, wrapV = 0, nearest = 0, reserved = 0;
};

// 材质描述表面颜色，surface 的前三个分量依次是金属度、粗糙度和神经材质混合比例
enum class Opacity : uint32_t { opaque,
								blend,
								mask };

struct Material {
	glm::vec4 color, surface;
	TextureRef colorMap, surfaceMap;
	TextureRef normalMap, occlusionMap, emissionMap;
	glm::vec4 emission{};
	Opacity opacity = Opacity::opaque;
	float alphaCutoff = .5f, normalScale = 1.f, occlusionStrength = 1.f;
};
struct Light {
	glm::vec4 position, power;
	glm::vec4 directionAndType{}, rangeAndCone{};
};
struct Mesh {
	uint32_t first, count;
};
// 以物体中心为旋转中心，按给定频率在初始姿态两侧往返移动
struct Motion {
	uint32_t mesh;
	glm::vec3 pivot, travel;
	float frequency, swing;
};
// 环绕观察时保留开场相机看到的目标，拖动改变观察角度，滚轮按比例改变相机到目标的距离
inline constexpr float initialYaw = .24f, initialPitch = .24f, initialZoom = 1.95f;
struct OrbitCamera {
	glm::vec3 target{};
	float distance = 0, yaw = initialYaw, pitch = initialPitch, verticalField = glm::radians(43.f);
};
struct Scene {
	OrbitCamera openingCamera;
	TextureRef environment;
	bool hasMasks = false;
	bool bloom = false;
	std::vector<Motion> motions;
	std::vector<glm::mat4> transforms{glm::mat4(1)};
	std::vector<Vertex> vertices;
	std::vector<Cluster> clusters;
	std::vector<Material> materials;
	std::vector<Light> lights;
	std::vector<Mesh> meshes;
	std::vector<std::string> names;
	std::vector<glm::uvec4> shadowDraws, transparentDraws;
	size_t fullTriangles = 0;
	std::vector<float> weights;
	std::vector<uint32_t> texels{0xffffffff};
	glm::vec3 center{};
	float radius = 1;
};

// 每帧传给显卡的数据，字段顺序与 shaders/frame.glsl 的布局一致
struct alignas(16) Frame {
	glm::mat4 viewProjection, inverseViewProjection, lightProjection;
	glm::vec4 eye, target;
	uint32_t width, height, frameIndex, seed;
	uint32_t clusterCount, lightCount, sampleCount, debugView;
	Parameters parameters;
	float sceneRadius;
	alignas(16) glm::mat4 previousProjection;
	glm::vec4 previousEye;
	uint32_t cameraMoved, fullDetail;
	alignas(16) glm::uvec4 environment;
};
static_assert(offsetof(Frame, previousProjection) == 272 && offsetof(Frame, environment) == 368 && sizeof(Frame) == 384 && sizeof(Vertex) == 48 && sizeof(Cluster) == 48);

// 读取场景文件与神经网络权重，返回准备上传到显卡的数据
Scene loadScene(const std::filesystem::path &path, const std::filesystem::path &model);

// 按帧对应的模拟时间更新各运动网格相对初始姿态的刚体变换
void animate(Scene &scene, double seconds);

// 在像素内部移动投影采样点，累积多帧时可得到边缘的覆盖比例
void jitterCamera(Frame &frame, unsigned sample);

// 根据观察角度、场景半径和输出尺寸生成当前帧的相机与光源投影
Frame camera(const Scene &scene, uint32_t width, uint32_t height, float yaw, float pitch, float zoom);
} // namespace dragon

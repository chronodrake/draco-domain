#include "mesh.hpp"
#include "package.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <glm/gtc/matrix_transform.hpp>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace dragon {
namespace {
using Json = nlohmann::json;

// 按文件中的顺序读取三个分量，用于坐标、颜色或尺寸
glm::vec3 readVector(const Json &values)
{
	return {values.at(0), values.at(1), values.at(2)};
}

// 读取工程自带的场景格式，用材质表中的编号将物体连接到相应的表面颜色和反光参数
void loadStudio(Scene &scene, const std::filesystem::path &path)
{
	auto document = Json::parse(std::ifstream(path));
	for (const auto &entry : document.at("materials")) {
		glm::vec4 color(readVector(entry.at("color")), entry.value("opacity", 1.f));
		glm::vec4 surface(entry.value("metal", 0.f), entry.value("rough", .5f), entry.value("neural", 0.f), 0);
		Material material{color, surface};
		if (color.a < 1.f)
			material.opacity = Opacity::blend;
		scene.materials.push_back(material);
	}

	for (const auto &object : document.at("objects")) {
		unsigned material = object.at("material");
		if (material >= scene.materials.size()) {
			throw std::runtime_error("Unknown material");
		}
		auto center = readVector(object.at("center"));
		if (object.contains("motion")) {
			const auto &motion = object.at("motion");
			scene.motions.push_back({unsigned(scene.meshes.size()), center, readVector(motion.at("travel")),
									 motion.value("frequency", 1.f), glm::radians(motion.value("swingDegrees", 0.f))});
		}
		scene.names.push_back(object.value("name", object.at("type").get<std::string>() + " " + std::to_string(scene.names.size() + 1)));
		if (object.at("type") == "sphere") {
			appendMesh(scene, makeSphere(center, object.at("radius")), material);
		}
		else if (object.at("type") == "box") {
			appendMesh(scene, makeBox(center, readVector(object.at("extent"))), material);
		}
		else {
			throw std::runtime_error("Unknown object type");
		}
	}

	for (const auto &light : document.at("lights")) {
		scene.lights.push_back({
			glm::vec4(readVector(light.at("position")), 1),
			glm::vec4(readVector(light.at("power")), 1),
			{},
			{light.value("range", 0.f), 0, 0, 0},
		});
	}
}

// 将透明表面从阴影和不透明绘制列表分出，保留它的完整三角形供体积合成之后绘制
void collectTransparentMeshes(Scene &scene)
{
	for (auto &draw : scene.shadowDraws) {
		unsigned material = unsigned(scene.vertices.at(draw.z).normal.w);
		if (scene.materials.at(material).opacity == Opacity::blend) {
			scene.transparentDraws.push_back(draw);
			draw.x = 0;
		}
	}
	for (Cluster &cluster : scene.clusters) {
		if (scene.materials.at(cluster.draw.z).opacity == Opacity::blend)
			cluster.draw.w = 3;
	}
}

// 求能包住全部顶点的中心和半径，用于设置相机距离和光照覆盖范围
void measureScene(Scene &scene)
{
	if (scene.vertices.empty()) {
		scene.center = glm::vec3(0);
		scene.radius = 1;
		return;
	}
	auto minimum = glm::vec3(scene.vertices.front().position);
	auto maximum = minimum;
	for (const Vertex &vertex : scene.vertices) {
		auto position = glm::vec3(vertex.position);
		minimum = glm::min(minimum, position);
		maximum = glm::max(maximum, position);
	}
	scene.center = (minimum + maximum) * .5f;
	scene.radius = std::max(.01f, glm::length(maximum - minimum) * .5f);
}

// 按着色器的读取顺序拼接材质和体积网络的参数，每组包含 8 × 4 加 4 × 9 个权重与偏置
void loadWeights(Scene &scene, const std::filesystem::path &path)
{
	auto network = Json::parse(std::ifstream(path));
	if (network.at("version") != 1 || network.at("layers") != Json::array({3, 8, 4})) {
		throw std::runtime_error("Expected version 1 dense 3-8-4 model");
	}
	for (const char *name : {"material", "volume"}) {
		auto weights = network.at(name).get<std::vector<float>>();
		if (weights.size() != 68) {
			throw std::runtime_error("Expected 68 network parameters");
		}
		for (float weight : weights) {
			if (!std::isfinite(weight)) {
				throw std::runtime_error("Non-finite network parameter");
			}
		}
		scene.weights.insert(scene.weights.end(), weights.begin(), weights.end());
	}
}

// 从第一盏灯朝向场景中心建立投影，用于比较物体表面与遮挡物到灯的深度
glm::mat4 makeLightProjection(const Scene &scene)
{
	auto position = glm::vec3(scene.lights.front().position);
	if (scene.lights.front().directionAndType.w == 1)
		position = scene.center - glm::vec3(scene.lights.front().directionAndType) * scene.radius * 2.f;
	auto direction = scene.center - position;
	if (glm::length(direction) < 1e-5f) {
		direction = {0, -1, 0};
	}
	glm::vec3 up(0, 1, 0);
	if (std::abs(glm::normalize(direction).y) > .99f) {
		up = {1, 0, 0};
	}

	float radius = scene.radius;
	auto projection = glm::orthoRH_ZO(-radius, radius, -radius, radius, .001f, glm::length(direction) + radius * 2);
	return projection * glm::lookAtRH(position, position + direction, up);
}
} // namespace

// 合并几何、光源和神经网络权重，返回后续渲染步骤共同读取的场景数据
Scene loadScene(const std::filesystem::path &path, const std::filesystem::path &model)
{
	Scene scene;
	if (path.extension() == ".drscene")
		scene = readPackage(path);
	else if (path.extension() == ".gltf" || path.extension() == ".glb") {
		loadGltf(scene, path);
	}
	else {
		loadStudio(scene, path);
	}

	if (!scene.motions.empty()) {
		scene.transforms.assign(scene.meshes.size(), glm::mat4(1));
		for (const Motion &motion : scene.motions) {
			const Mesh &mesh = scene.meshes.at(motion.mesh);
			size_t end = scene.vertices.size();
			if (motion.mesh + 1 < scene.meshes.size())
				end = scene.meshes[motion.mesh + 1].first;
			if (end < mesh.first || end > scene.vertices.size())
				throw std::runtime_error("Invalid animated mesh range");
			// 齐次坐标的第四个分量在上传时携带变换编号，着色器投影前会将它还原为一
			for (size_t index = mesh.first; index < end; ++index)
				scene.vertices[index].position.w = float(motion.mesh + 2);
		}
	}
	for (const Material &material : scene.materials)
		if (material.opacity == Opacity::mask)
			scene.hasMasks = true;
	collectTransparentMeshes(scene);
	measureScene(scene);
	if (scene.lights.empty()) {
		auto position = scene.center + glm::vec3(1, 2, 1) * scene.radius;
		auto power = glm::vec3(scene.radius * scene.radius * 12.f);
		scene.lights.push_back({glm::vec4(position, 1), glm::vec4(power, 1)});
	}
	loadWeights(scene, model);
	return scene;
}

// 根据绝对时间计算平移和绕竖轴的旋转，离屏实验重复运行时会得到相同的姿态
void animate(Scene &scene, double seconds)
{
	for (const Motion &motion : scene.motions) {
		float phase = float(std::sin(seconds * 6.283185307179586 * motion.frequency));
		auto matrix = glm::translate(glm::mat4(1), motion.pivot + phase * motion.travel);
		matrix = glm::rotate(matrix, phase * motion.swing, glm::vec3(0, 1, 0));
		scene.transforms.at(motion.mesh) = glm::translate(matrix, -motion.pivot);
	}
}

// 按给定进制翻转整数的各位，将连续帧均匀分布到像素内部
float radicalInverse(unsigned index, unsigned base)
{
	float result = 0, place = 1.f / float(base);
	while (index > 0) {
		result += float(index % base) * place;
		index /= base;
		place /= float(base);
	}
	return result;
}

// 以二进制和三进制低差异序列偏移屏幕坐标，同时更新像素反投影所需的逆矩阵
void jitterCamera(Frame &frame, unsigned sample)
{
	glm::mat4 jitter(1);
	unsigned point = sample % 64 + 1;
	jitter[3][0] = (radicalInverse(point, 2) - .5f) * 2.f / float(frame.width);
	jitter[3][1] = (radicalInverse(point, 3) - .5f) * 2.f / float(frame.height);
	frame.viewProjection = jitter * frame.viewProjection;
	frame.inverseViewProjection = glm::inverse(frame.viewProjection);
}

// 以场景中心为观察目标计算相机位置，两个角度以弧度计，缩放值以场景半径为单位
Frame camera(const Scene &scene, uint32_t width, uint32_t height, float yaw, float pitch, float zoom)
{
	const OrbitCamera &opening = scene.openingCamera;
	bool composedView = opening.distance > 0;
	auto target = composedView ? opening.target : scene.center;
	float distance = composedView ? opening.distance * zoom / initialZoom : scene.radius * zoom;
	yaw += opening.yaw - initialYaw;
	pitch = std::clamp(pitch + opening.pitch - initialPitch, -1.5f, 1.5f);
	auto direction = glm::vec3(cos(pitch) * sin(yaw), sin(pitch), cos(pitch) * cos(yaw));
	auto eye = target + direction * distance;
	auto projection = glm::perspectiveRH_ZO(opening.verticalField, float(width) / height,
											scene.radius * .005f, glm::length(eye - scene.center) + scene.radius * 4.f);
	projection[1][1] *= -1; // 将相机向上的方向映射到屏幕上方

	Frame frame{};
	frame.viewProjection = projection * glm::lookAtRH(eye, target, {0, 1, 0});
	frame.inverseViewProjection = glm::inverse(frame.viewProjection);
	frame.lightProjection = makeLightProjection(scene);
	frame.eye = glm::vec4(eye, 1);
	frame.target = glm::vec4(target, 1);
	frame.environment = {scene.environment.start, scene.environment.width, scene.environment.height, 0};

	frame.width = width;
	frame.height = height;
	frame.seed = 1;
	frame.clusterCount = static_cast<uint32_t>(scene.clusters.size());
	frame.lightCount = static_cast<uint32_t>(scene.lights.size());
	frame.sampleCount = 1;
	frame.sceneRadius = scene.radius;
	return frame;
}
} // namespace dragon

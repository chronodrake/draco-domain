#include "mesh.hpp"

#include <nlohmann/json.hpp>
#define TINYGLTF_NO_INCLUDE_JSON
#define TINYGLTF_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#define TINYGLTF_NO_STB_IMAGE_WRITE
#include <algorithm>
#include <cstring>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <numeric>
#include <stdexcept>
#include <tiny_gltf.h>

namespace dragon {
namespace {

// glTF 可在同一块内存中交错存放位置和法线，stride 表示两个相邻元素起点之间的字节数
struct AttributeView {
	const unsigned char *data;
	size_t stride;
	size_t count;
};

// 按 glTF 的字段描述定位第一个元素，并检查最后一个元素也在文件给定的内存范围内
AttributeView findAttribute(const tinygltf::Model &model, int index, int expectedType)
{
	const auto &attribute = model.accessors.at(index);
	if (attribute.sparse.isSparse || attribute.type != expectedType || attribute.bufferView < 0) {
		throw std::runtime_error("Unsupported glTF accessor");
	}
	const auto &region = model.bufferViews.at(attribute.bufferView);
	const auto &bytes = model.buffers.at(region.buffer).data;
	int stride = attribute.ByteStride(region);
	size_t elementSize = size_t(tinygltf::GetComponentSizeInBytes(attribute.componentType)) * tinygltf::GetNumComponentsInType(attribute.type);

	if (region.byteOffset > bytes.size() || region.byteLength > bytes.size() - region.byteOffset) {
		throw std::runtime_error("Invalid glTF buffer view");
	}
	if (stride <= 0 || attribute.count == 0 || attribute.byteOffset > region.byteLength) {
		throw std::runtime_error("Invalid glTF attribute");
	}
	size_t available = region.byteLength - attribute.byteOffset;
	if (elementSize > available || attribute.count - 1 > (available - elementSize) / size_t(stride)) {
		throw std::runtime_error("Attribute extends past glTF buffer view");
	}
	return {bytes.data() + region.byteOffset + attribute.byteOffset, size_t(stride), attribute.count};
}

// 从文件的二进制区域读取三个浮点分量，供顶点位置和法线共用
std::vector<glm::vec3> readVectors(const tinygltf::Model &model, int attributeIndex)
{
	if (model.accessors.at(attributeIndex).componentType != TINYGLTF_COMPONENT_TYPE_FLOAT) {
		throw std::runtime_error("Expected float VEC3");
	}
	auto attribute = findAttribute(model, attributeIndex, TINYGLTF_TYPE_VEC3);
	std::vector<glm::vec3> values(attribute.count);
	for (size_t index = 0; index < values.size(); ++index) {
		std::memcpy(&values[index].x, attribute.data + index * attribute.stride, 3 * sizeof(float));
	}
	return values;
}

// 读取组成三角形的顶点编号，文件省略编号时按顶点原有顺序组装
std::vector<unsigned> readIndices(const tinygltf::Model &model, int attributeIndex, size_t vertexCount)
{
	if (attributeIndex < 0) {
		std::vector<unsigned> indices(vertexCount);
		std::iota(indices.begin(), indices.end(), 0u);
		return indices;
	}
	auto attribute = findAttribute(model, attributeIndex, TINYGLTF_TYPE_SCALAR);
	int componentType = model.accessors.at(attributeIndex).componentType;
	if (componentType != TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE &&
		componentType != TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT &&
		componentType != TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT) {
		throw std::runtime_error("Invalid glTF index type");
	}
	size_t componentSize = tinygltf::GetComponentSizeInBytes(componentType);
	std::vector<unsigned> indices(attribute.count, 0);
	for (size_t index = 0; index < indices.size(); ++index) {
		std::memcpy(&indices[index], attribute.data + index * attribute.stride, componentSize);
	}
	return indices;
}

// 将各三角形的朝向按面积累加到相邻顶点，供缺少法线的模型生成平滑表面
std::vector<glm::vec3> makeNormals(const std::vector<glm::vec3> &positions, const std::vector<unsigned> &indices)
{
	std::vector<glm::vec3> normals(positions.size(), glm::vec3(0));
	for (size_t corner = 0; corner < indices.size(); corner += 3) {
		auto first = indices[corner];
		auto second = indices[corner + 1];
		auto third = indices[corner + 2];
		auto normal = glm::cross(positions.at(second) - positions.at(first), positions.at(third) - positions.at(first));
		normals[first] += normal;
		normals[second] += normal;
		normals[third] += normal;
	}
	return normals;
}

// 读取模型中的纹理坐标，支持浮点值和文件中归一化保存的八位或十六位整数
std::vector<glm::vec2> readCoordinates(const tinygltf::Model &model, const tinygltf::Primitive &primitive,
									   const std::string &name, size_t count)
{
	std::vector<glm::vec2> coordinates(count, glm::vec2(0));
	auto field = primitive.attributes.find(name);
	if (field == primitive.attributes.end())
		return coordinates;
	const auto &accessor = model.accessors.at(field->second);
	auto attribute = findAttribute(model, field->second, TINYGLTF_TYPE_VEC2);
	if (attribute.count != count)
		throw std::runtime_error("Texture coordinate count does not match vertices");
	for (size_t index = 0; index < count; ++index) {
		const auto *data = attribute.data + index * attribute.stride;
		if (accessor.componentType == TINYGLTF_COMPONENT_TYPE_FLOAT) {
			std::memcpy(&coordinates[index].x, data, 2 * sizeof(float));
		}
		else if (accessor.normalized && accessor.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE) {
			coordinates[index] = glm::vec2(data[0], data[1]) / 255.f;
		}
		else if (accessor.normalized && accessor.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT) {
			uint16_t pair[2];
			std::memcpy(pair, data, sizeof(pair));
			coordinates[index] = glm::vec2(pair[0], pair[1]) / 65535.f;
		}
		else
			throw std::runtime_error("Unsupported texture coordinate type");
	}
	return coordinates;
}

// 将一组共享材质的三角形变换到世界坐标，再交给网格分块程序
void readPrimitive(Scene &scene, const tinygltf::Model &model, const tinygltf::Primitive &primitive,
				   const glm::mat4 &worldTransform)
{
	if (primitive.mode != TINYGLTF_MODE_TRIANGLES && primitive.mode != -1) {
		throw std::runtime_error("Only triangle primitives are supported");
	}
	Shape shape;
	auto positions = readVectors(model, primitive.attributes.at("POSITION"));
	shape.indices = readIndices(model, primitive.indices, positions.size());
	if (shape.indices.size() % 3 != 0) {
		throw std::runtime_error("Incomplete triangle");
	}

	std::vector<glm::vec3> normals;
	if (primitive.attributes.contains("NORMAL")) {
		normals = readVectors(model, primitive.attributes.at("NORMAL"));
	}
	else {
		normals = makeNormals(positions, shape.indices);
	}

	// 法线描述表面朝向，使用逆转置矩阵可在物体沿不同方向缩放时保持法线垂直于表面
	auto firstCoordinates = readCoordinates(model, primitive, "TEXCOORD_0", positions.size());
	auto secondCoordinates = readCoordinates(model, primitive, "TEXCOORD_1", positions.size());
	auto normalTransform = glm::transpose(glm::inverse(glm::mat3(worldTransform)));
	for (size_t index = 0; index < positions.size(); ++index) {
		auto normal = normalTransform * normals.at(index);
		if (glm::dot(normal, normal) < 1e-12f) {
			normal = {0, 1, 0};
		}
		auto position = worldTransform * glm::vec4(positions[index], 1);
		shape.vertices.push_back({position, glm::vec4(glm::normalize(normal), 0), glm::vec4(firstCoordinates[index], secondCoordinates[index])});
	}

	unsigned material = static_cast<unsigned>(scene.materials.size() - 1);
	if (primitive.material >= 0) {
		material = static_cast<unsigned>(primitive.material);
		if (material >= model.materials.size()) {
			throw std::runtime_error("Invalid material index");
		}
	}
	appendMesh(scene, shape, material);
}

// 读取节点相对父节点的变换，支持完整矩阵以及分别保存的平移、旋转和缩放
glm::mat4 localTransform(const tinygltf::Node &node)
{
	glm::mat4 transform(1);
	if (node.matrix.size() == 16) {
		for (int index = 0; index < 16; ++index) {
			transform[index / 4][index % 4] = static_cast<float>(node.matrix[index]);
		}
		return transform;
	}

	const auto &translation = node.translation;
	const auto &rotation = node.rotation;
	const auto &scale = node.scale;
	if (translation.size() == 3) {
		transform = glm::translate(transform, glm::vec3(translation[0], translation[1], translation[2]));
	}
	if (rotation.size() == 4) {
		transform *= glm::mat4_cast(glm::quat(rotation[3], rotation[0], rotation[1], rotation[2]));
	}
	if (scale.size() == 3) {
		transform = glm::scale(transform, glm::vec3(scale[0], scale[1], scale[2]));
	}
	return transform;
}

// 按节点的世界变换导入点光源、方向光和聚光灯，glTF 规定局部负 Z 轴为照射方向
void readLight(Scene &scene, const tinygltf::Light &source, const glm::mat4 &world)
{
	glm::vec3 color(1);
	if (source.color.size() == 3)
		color = {source.color[0], source.color[1], source.color[2]};
	float type = 0;
	if (source.type == "directional")
		type = 1;
	else if (source.type == "spot")
		type = 2;
	auto direction = glm::normalize(glm::vec3(world * glm::vec4(0, 0, -1, 0)));
	scene.lights.push_back({
		world * glm::vec4(0, 0, 0, 1),
		glm::vec4(color * float(source.intensity), 1),
		glm::vec4(direction, type),
		{source.range, std::cos(source.spot.innerConeAngle), std::cos(source.spot.outerConeAngle), 0},
	});
}

// 使用透视相机的世界位置和镜头方向建立开场视角，节点中的 orbitDistance 给出镜头到环绕中心的距离
void readOpeningCamera(Scene &scene, const tinygltf::Camera &camera, const tinygltf::Value &extras, const glm::mat4 &world)
{
	if (camera.type != "perspective" || !extras.Has("orbitDistance") || scene.openingCamera.distance > 0)
		return;
	const auto &field = extras.Get("orbitDistance");
	float distance = float(field.GetNumberAsDouble());
	auto backward = glm::normalize(glm::vec3(world[2]));
	if (!field.IsNumber() || !(distance > 0) || !std::isfinite(distance) ||
		!std::isfinite(backward.y) || !(camera.perspective.yfov > 0 && camera.perspective.yfov < glm::pi<double>()))
		throw std::runtime_error("Invalid opening camera");
	scene.openingCamera = {glm::vec3(world[3]) - backward * distance, distance,
						   std::atan2(backward.x, backward.z), std::asin(std::clamp(backward.y, -1.f, 1.f)),
						   float(camera.perspective.yfov)};
}

// 沿父子关系累计变换，记录当前访问路径以发现循环引用
void readNode(Scene &scene, const tinygltf::Model &model, int index, const glm::mat4 &parent, std::vector<bool> &visiting)
{
	const auto &node = model.nodes.at(index);
	if (visiting[index]) {
		throw std::runtime_error("Cycle in glTF nodes");
	}
	visiting[index] = true;
	auto world = parent * localTransform(node);
	if (node.camera >= 0)
		readOpeningCamera(scene, model.cameras.at(node.camera), node.extras, world);
	if (node.light >= 0)
		readLight(scene, model.lights.at(node.light), world);
	if (node.mesh >= 0) {
		for (const auto &primitive : model.meshes.at(node.mesh).primitives) {
			readPrimitive(scene, model, primitive, world);
			scene.names.push_back(node.name.empty() ? "Node " + std::to_string(index) : node.name);
		}
	}
	for (int child : node.children) {
		readNode(scene, model, child, world, visiting);
	}
	visiting[index] = false;
}

// 将 glTF 的环绕常量转换成引擎中的重复、边缘钳制或镜像重复模式
uint32_t wrapMode(int mode)
{
	if (mode == TINYGLTF_TEXTURE_WRAP_CLAMP_TO_EDGE)
		return 1;
	if (mode == TINYGLTF_TEXTURE_WRAP_MIRRORED_REPEAT)
		return 2;
	return 0;
}

// 将解码后的图像追加到公共像素缓冲，多个材质引用同一图像时共用一份像素
template <typename TextureInfo>
TextureRef readTexture(Scene &scene, const tinygltf::Model &model,
					   const TextureInfo &info, std::map<int, unsigned> &offsets)
{
	if (info.index < 0)
		return {};
	const auto &texture = model.textures.at(info.index);
	const auto &image = model.images.at(texture.source);
	if (info.texCoord < 0 || info.texCoord > 1 || image.bits != 8 || image.component != 4 ||
		image.width <= 0 || image.height <= 0 || image.image.size() != size_t(image.width) * image.height * 4) {
		throw std::runtime_error("Expected an 8-bit RGBA texture and TEXCOORD_0 or TEXCOORD_1");
	}
	auto found = offsets.find(texture.source);
	if (found == offsets.end()) {
		unsigned start = unsigned(scene.texels.size());
		for (size_t pixel = 0; pixel < image.image.size(); pixel += 4) {
			uint32_t value;
			std::memcpy(&value, image.image.data() + pixel, sizeof(value));
			scene.texels.push_back(value);
		}
		found = offsets.emplace(texture.source, start).first;
	}
	TextureRef result{found->second, unsigned(image.width), unsigned(image.height), unsigned(info.texCoord)};
	if (texture.sampler >= 0) {
		const auto &sampler = model.samplers.at(texture.sampler);
		result.wrapU = wrapMode(sampler.wrapS);
		result.wrapV = wrapMode(sampler.wrapT);
		result.nearest = sampler.magFilter == TINYGLTF_TEXTURE_FILTER_NEAREST;
	}
	return result;
}
} // namespace

// 载入 glTF 文本文件或 GLB 二进制文件，将默认场景的网格和材质写入场景快照
void loadGltf(Scene &scene, const std::filesystem::path &path)
{
	tinygltf::Model model;
	tinygltf::TinyGLTF loader;

	auto encoded = path.u8string();
	std::string filename(encoded.begin(), encoded.end());
	std::string error, warning;
	bool loaded;
	if (path.extension() == ".glb") {
		loaded = loader.LoadBinaryFromFile(&model, &error, &warning, filename);
	}
	else {
		loaded = loader.LoadASCIIFromFile(&model, &error, &warning, filename);
	}
	if (!loaded) {
		throw std::runtime_error("glTF: " + error);
	}

	std::map<int, unsigned> imageOffsets;
	for (const auto &material : model.materials) {
		const auto &surface = material.pbrMetallicRoughness;
		const auto &color = surface.baseColorFactor;
		Material entry;
		entry.color = {color.at(0), color.at(1), color.at(2), color.at(3)};
		entry.surface = {surface.metallicFactor, surface.roughnessFactor, 0, 0};
		entry.colorMap = readTexture(scene, model, surface.baseColorTexture, imageOffsets);
		entry.surfaceMap = readTexture(scene, model, surface.metallicRoughnessTexture, imageOffsets);
		entry.normalMap = readTexture(scene, model, material.normalTexture, imageOffsets);
		entry.occlusionMap = readTexture(scene, model, material.occlusionTexture, imageOffsets);
		entry.emissionMap = readTexture(scene, model, material.emissiveTexture, imageOffsets);
		if (material.emissiveFactor.size() == 3)
			entry.emission = {material.emissiveFactor[0], material.emissiveFactor[1], material.emissiveFactor[2], 0};
		entry.normalScale = float(material.normalTexture.scale);
		entry.occlusionStrength = float(material.occlusionTexture.strength);
		entry.alphaCutoff = float(material.alphaCutoff);
		if (material.alphaMode == "MASK")
			entry.opacity = Opacity::mask;
		if (material.alphaMode == "BLEND")
			entry.opacity = Opacity::blend;
		scene.materials.push_back(entry);
	}
	// 模型可以不给三角形指定材质，最后一项为这种情况提供默认灰色
	scene.materials.push_back({{.7, .7, .7, 1}, {0, .5, 0, 0}});

	std::vector<bool> visiting(model.nodes.size());
	const auto &activeScene = model.scenes.at(std::max(0, model.defaultScene));
	if (activeScene.extras.Has("bloom")) {
		const auto &field = activeScene.extras.Get("bloom");
		if (!field.IsBool())
			throw std::runtime_error("Expected a boolean bloom setting");
		scene.bloom = field.Get<bool>();
	}
	// 全景图按经纬度存储远方环境，与材质纹理共用像素缓冲，可同时用于背景和反射
	if (activeScene.extras.Has("environmentTexture")) {
		const auto &field = activeScene.extras.Get("environmentTexture");
		if (!field.IsInt() || field.GetNumberAsInt() < 0)
			throw std::runtime_error("Invalid environment texture index");
		tinygltf::TextureInfo info;
		info.index = field.GetNumberAsInt();
		scene.environment = readTexture(scene, model, info, imageOffsets);
	}
	for (int root : activeScene.nodes) {
		readNode(scene, model, root, glm::mat4(1), visiting);
	}
}
} // namespace dragon

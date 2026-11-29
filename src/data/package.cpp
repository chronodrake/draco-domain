#include "package.hpp"
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <array>
#include <windows.h>

#include <bcrypt.h>
#include <fstream>
#include <nlohmann/json.hpp>
#include <span>
#include <stdexcept>

namespace dragon {
namespace {
using Json = nlohmann::json;
constexpr std::array<char, 8> signature{'D', 'R', 'S', 'C', 'N', '0', '0', '1'};
struct Section {
	std::string name;
	std::span<const std::byte> bytes;
	size_t stride;
};

// 计算每段原始字节的 SHA-256，以十六进制写入资源目录，加载时逐段核对
std::string digest(std::span<const std::byte> bytes)
{
	if (bytes.size() > ULONG_MAX)
		throw std::runtime_error("Package section exceeds four GiB");
	std::array<unsigned char, 32> hash{};
	auto input = reinterpret_cast<unsigned char *>(const_cast<std::byte *>(bytes.data()));
	if (BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, input, static_cast<ULONG>(bytes.size()), hash.data(), ULONG(hash.size())) < 0)
		throw std::runtime_error("Cannot hash package data");
	std::string result;
	constexpr char digits[] = "0123456789abcdef";
	for (auto byte : hash) {
		result.push_back(digits[byte / 16]);
		result.push_back(digits[byte % 16]);
	}
	return result;
}

// 将一组固定布局的场景记录作为连续字节交给包写入器
template <typename Value>
Section section(const char *name, const std::vector<Value> &values)
{
	static_assert(std::is_trivially_copyable_v<Value>);
	return {name, std::as_bytes(std::span(values)), sizeof(Value)};
}

// 先检查文件签名和目录长度，再读取 JSON 目录，文件游标随后位于第一个数据段开头
Json readDirectory(std::istream &file)
{
	std::array<char, 8> magic{};
	uint32_t length{};
	file.read(magic.data(), magic.size());
	file.read(reinterpret_cast<char *>(&length), sizeof(length));
	if (!file || magic != signature || length == 0 || length > 16 * 1024 * 1024)
		throw std::runtime_error("Invalid scene package header");
	std::string directory(length, '\0');
	if (!file.read(directory.data(), length))
		throw std::runtime_error("Truncated scene package directory");
	return Json::parse(directory);
}

// 仅在文件剩余长度足够时分配记录数组，并核对该段哈希与当前程序的结构体大小
template <typename Value>
void readSection(std::istream &file, const Json &directory, const char *name, std::vector<Value> &values, uint64_t &remaining)
{
	const auto &entry = directory.at(name);
	uint64_t bytes = entry.at("bytes");
	if (entry.at("stride") != sizeof(Value) || bytes % sizeof(Value) || bytes > remaining || bytes > ULONG_MAX)
		throw std::runtime_error(std::string("Invalid package section: ") + name);
	values.resize(size_t(bytes / sizeof(Value)));
	if (bytes && !file.read(reinterpret_cast<char *>(values.data()), bytes))
		throw std::runtime_error("Truncated package payload");
	if (digest(std::as_bytes(std::span(values))) != entry.at("sha256").get<std::string>())
		throw std::runtime_error(std::string("Checksum mismatch: ") + name);
	remaining -= bytes;
}

// 检查包中各网格、材质和纹理范围，避免无效编号作为显卡地址或着色器数组下标
void checkScene(const Scene &scene)
{
	if (scene.lights.empty() || (!scene.vertices.empty() && (scene.materials.empty() || scene.clusters.empty())))
		throw std::runtime_error("Scene package is missing required geometry or lighting");
	for (const auto &mesh : scene.meshes) {
		if (mesh.first > scene.vertices.size() || mesh.count > scene.vertices.size() - mesh.first || mesh.count % 3)
			throw std::runtime_error("Invalid mesh range in package");
	}
	for (const auto &cluster : scene.clusters) {
		if (cluster.draw.x > scene.vertices.size() || cluster.draw.y > scene.vertices.size() - cluster.draw.x || cluster.draw.z >= scene.materials.size())
			throw std::runtime_error("Invalid cluster range in package");
	}
	for (const auto &vertex : scene.vertices) {
		float material = vertex.normal.w;
		if (!(material >= 0 && material < float(scene.materials.size())) || material != std::floor(material))
			throw std::runtime_error("Invalid vertex material in package");
	}
	for (const auto &material : scene.materials)
		for (const auto &map : {material.colorMap, material.surfaceMap, material.normalMap, material.occlusionMap, material.emissionMap}) {
			if (map.start > scene.texels.size() || uint64_t(map.width) * map.height > scene.texels.size() - map.start)
				throw std::runtime_error("Invalid texture range in package");
		}
}
} // namespace

// 写入带版本号的资源目录和场景数据段，最后以原子替换发布完整的新文件
bool writePackage(const Scene &scene, const std::filesystem::path &output)
{
	std::array sections{
		section("vertices", scene.vertices),
		section("clusters", scene.clusters),
		section("materials", scene.materials),
		section("lights", scene.lights),
		section("meshes", scene.meshes),
		section("texels", scene.texels),
		section("motions", scene.motions),
	};
	Json directory;
	for (const auto &entry : sections) {
		directory[entry.name] = {{"bytes", entry.bytes.size()}, {"stride", entry.stride}, {"sha256", digest(entry.bytes)}};
	}
	directory["names"] = scene.names;
	if (scene.bloom)
		directory["bloom"] = true;
	const auto &camera = scene.openingCamera;
	if (camera.distance > 0)
		directory["orbitCamera"] = {camera.target.x, camera.target.y, camera.target.z, camera.distance, camera.yaw, camera.pitch, camera.verticalField};
	if (scene.environment.width)
		directory["environment"] = {scene.environment.start, scene.environment.width, scene.environment.height};
	if (std::filesystem::exists(output)) {
		try {
			std::ifstream existing(output, std::ios::binary);
			if (readDirectory(existing) == directory) {
				readPackage(output);
				return false;
			}
		}
		catch (const std::exception &) {
			// 旧包不完整时通过下方临时文件重新构建
		}
	}
	std::string text = directory.dump();
	uint32_t length = static_cast<uint32_t>(text.size());
	if (text.size() != length || length > 16 * 1024 * 1024)
		throw std::runtime_error("Scene package directory too large");
	auto temporary = output;
	temporary += L"." + std::to_wstring(GetCurrentProcessId()) + L".tmp";
	try {
		std::ofstream file(temporary, std::ios::binary);
		file.write(signature.data(), signature.size()).write(reinterpret_cast<const char *>(&length), sizeof(length)).write(text.data(), length);
		for (const auto &entry : sections)
			file.write(reinterpret_cast<const char *>(entry.bytes.data()), entry.bytes.size());
		file.close();
		if (!file || !MoveFileExW(temporary.c_str(), output.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
			throw std::runtime_error("Cannot publish scene package");
	}
	catch (...) {
		std::error_code ignored;
		std::filesystem::remove(temporary, ignored);
		throw;
	}
	return true;
}

// 恢复通过校验的静态场景，并由完整网格范围重建阴影绘制命令
Scene readPackage(const std::filesystem::path &path)
{
	std::ifstream file(path, std::ios::binary);
	auto directory = readDirectory(file);
	uint64_t remaining = std::filesystem::file_size(path) - uint64_t(file.tellg());
	Scene scene;
	readSection(file, directory, "vertices", scene.vertices, remaining);
	readSection(file, directory, "clusters", scene.clusters, remaining);
	if (directory.at("materials").at("stride") == sizeof(Material)) {
		readSection(file, directory, "materials", scene.materials, remaining);
	}
	else {
		// 旧包只存放基础颜色和金属粗糙度纹理，补上新材质字段的默认值
		struct LegacyMaterial {
			glm::vec4 color, surface;
			TextureRef colorMap, surfaceMap;
		};
		std::vector<LegacyMaterial> legacy;
		readSection(file, directory, "materials", legacy, remaining);
		for (const auto &old : legacy) {
			Material material{old.color, old.surface, old.colorMap, old.surfaceMap};
			if (old.surface.w == 1)
				material.opacity = Opacity::blend;
			scene.materials.push_back(material);
		}
	}
	readSection(file, directory, "lights", scene.lights, remaining);
	readSection(file, directory, "meshes", scene.meshes, remaining);
	readSection(file, directory, "texels", scene.texels, remaining);
	scene.bloom = directory.value("bloom", false);
	if (directory.contains("environment")) {
		auto fields = directory.at("environment").get<std::array<uint32_t, 3>>();
		if (!fields[1] || !fields[2] || fields[0] > scene.texels.size() ||
			uint64_t(fields[1]) * fields[2] > scene.texels.size() - fields[0])
			throw std::runtime_error("Invalid environment pixels in package");
		scene.environment = {fields[0], fields[1], fields[2]};
	}
	if (directory.contains("orbitCamera")) {
		auto fields = directory.at("orbitCamera").get<std::array<float, 7>>();
		for (float value : fields)
			if (!std::isfinite(value))
				throw std::runtime_error("Invalid camera value in package");
		if (!(fields[3] > 0 && fields[6] > 0 && fields[6] < glm::radians(180.f)))
			throw std::runtime_error("Invalid camera lens in package");
		scene.openingCamera = {{fields[0], fields[1], fields[2]}, fields[3], fields[4], fields[5], fields[6]};
	}
	if (directory.contains("motions"))
		readSection(file, directory, "motions", scene.motions, remaining);
	if (remaining)
		throw std::runtime_error("Unexpected trailing package data");
	checkScene(scene);
	for (Vertex &vertex : scene.vertices)
		vertex.position.w = 1;
	scene.names = directory.at("names").get<std::vector<std::string>>();
	if (scene.names.size() != scene.meshes.size())
		throw std::runtime_error("Scene object table does not match geometry");
	for (const auto &mesh : scene.meshes) {
		scene.shadowDraws.push_back({mesh.count, 1, mesh.first, 0});
		scene.fullTriangles += mesh.count / 3;
	}
	return scene;
}
} // namespace dragon

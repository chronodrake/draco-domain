#include "recipe.hpp"

namespace dragon {
namespace {
// 每个编号指向帧图登记的一项资源，着色步骤通过编号找到同一份场景数据
struct SurfaceResources {
	Id frame;
	Id vertices;
	Id transforms;
	Id materials;
	Id texels;
	Id lights;
	Id weights;
	Id radiance;
};

// 登记只读的场景数组，上传清单保留原始内存的视图，场景必须活到设备完成上传
template <typename Value>
Id importBuffer(FrameGraph &graph, Upload &upload, const std::string &name,
				const std::vector<Value> &values, Kind kind = Kind::buffer)
{
	auto bytes = std::as_bytes(std::span(values));
	upload.buffers[name] = bytes;
	return graph.resource({name, kind, Format::none, bytes.size(), true});
}

// 登记与输出图像同尺寸的纹理，history 表示下一帧仍然需要读取其中的数据
Id addImage(FrameGraph &graph, const std::string &name, Format format, bool history = false)
{
	return graph.resource({name, Kind::texture, format, 0, false, history});
}

// 登记查找射线与三角形交点的空间索引，记录构建每个网格索引所需的顶点范围
void addRayScene(FrameGraph &graph, Upload &upload, const Scene &scene, std::vector<Use> &shading)
{
	Id acceleration = graph.resource({"world", Kind::acceleration, Format::none, 0, true});
	shading.push_back({acceleration, Access::accelerationRead, 1, 4});
	upload.positions = "vertices";
	upload.movingInstances = !scene.motions.empty();
	if (upload.movingInstances)
		graph.pass({"Update ray tracing instances", Job::updateInstances, {{acceleration, Access::accelerationWrite}}});
	for (const Mesh &mesh : scene.meshes) {
		unsigned material = unsigned(scene.vertices.at(mesh.first).normal.w);
		auto opacity = scene.materials.at(material).opacity;
		upload.geometry.push_back({mesh.first, mesh.count, sizeof(Vertex), opacity != Opacity::blend, opacity == Opacity::mask});
	}
}

// 镂空材质使用纹理的透明通道决定哪些像素可以写入深度，阴影和主视图采用同一判定
void enableMask(Pass &pass, const SurfaceResources &surface, bool shadow)
{
	pass.uses.push_back({surface.materials, Access::shaderRead, 1, 2});
	pass.uses.push_back({surface.texels, Access::shaderRead, 1, 5});
	pass.shaders = {shadow ? "maskShadow.vert" : "maskVisibility.vert", shadow ? "maskShadow.frag" : "maskVisibility.frag"};
}

// 先按相机视野剔除不可见的网格块，再把每个像素最靠近相机的三角形编号写入图像
Id addVisibility(FrameGraph &graph, Upload &upload, const Scene &scene, const SurfaceResources &surface)
{
	Id clusters = importBuffer(graph, upload, "clusters", scene.clusters);
	Id commands = graph.resource({"draws", Kind::buffer, Format::none, scene.clusters.size() * 16});
	Id visibility = addImage(graph, "visibility", Format::id);
	Id depth = addImage(graph, "depth", Format::depth);
	Id previousDepth = graph.resource({"coarse depth", Kind::texture, Format::tileDepth, 0, false, true, 16});
	unsigned clusterCount = static_cast<unsigned>(scene.clusters.size());

	// 每组 64 个计算线程，每个线程为一个网格块写入绘制命令
	Pass culling{"Frustum culling", Job::compute};
	culling.uses = {
		{surface.frame, Access::uniform, 0, 0},
		{clusters, Access::shaderRead, 1, 1},
		{previousDepth, Access::shaderRead, 2, 4},
		{commands, Access::shaderWrite, 2, 0},
	};
	if (scene.motions.empty()) {
		culling.shaders = {"cull.comp"};
	}
	else {
		culling.uses.push_back({surface.vertices, Access::shaderRead, 1, 0});
		culling.uses.push_back({surface.transforms, Access::shaderRead, 1, 6});
		culling.shaders = {"cullMoving.comp"};
	}
	culling.independentCompute = true;
	culling.count = (clusterCount + 63) / 64;
	graph.pass(std::move(culling));

	Pass drawing{"Visibility", Job::raster};
	drawing.uses = {
		{surface.frame, Access::uniform, 0, 0},
		{surface.vertices, Access::vertexRead, 1, 0},
		{surface.transforms, Access::vertexRead, 1, 6},
		{commands, Access::indirect},
		{visibility, Access::color},
		{depth, Access::depth},
	};
	drawing.shaders = {"visibility.vert", "visibility.frag"};
	if (scene.hasMasks)
		enableMask(drawing, surface, false);
	drawing.count = clusterCount;
	graph.pass(std::move(drawing));

	Id counters = graph.resource({"captured draws", Kind::buffer, Format::none, size_t(clusterCount) * 16});
	graph.pass({"Capture visible draws", Job::drawStatistics, {{commands, Access::copySource}, {counters, Access::copyDestination}}, {}, clusterCount, true});
	Pass reduce{"Coarse depth", Job::compute};
	reduce.uses = {{depth, Access::sample, 2, 3}, {previousDepth, Access::shaderWrite, 2, 4}};
	reduce.shaders = {"depth.comp"};
	reduce.pixelsPerGroup = 16;
	graph.pass(std::move(reduce));
	return visibility;
}

// 从第一盏灯的位置绘制深度图，光照步骤通过比较深度判断表面是否处于阴影中
Id addShadow(FrameGraph &graph, Upload &upload, const SurfaceResources &surface, const Scene &scene)
{
	Id depth = addImage(graph, "shadow", Format::depth);
	Id commands = importBuffer(graph, upload, "shadow draws", scene.shadowDraws);
	Pass shadow{"Shadow map", Job::raster};
	shadow.uses = {
		{surface.frame, Access::uniform, 0, 0},
		{surface.vertices, Access::vertexRead, 1, 0},
		{surface.transforms, Access::vertexRead, 1, 6},
		{depth, Access::depth},
		{commands, Access::indirect},
	};
	shadow.shaders = {"shadow.vert"};
	if (scene.hasMasks)
		enableMask(shadow, surface, true);
	shadow.count = static_cast<unsigned>(scene.shadowDraws.size());
	graph.pass(std::move(shadow));
	return depth;
}

// 为每个屏幕小块和深度范围建立一组可见光源标记，八盏以内直接遍历全部灯光
Id addLightClusters(FrameGraph &graph, const SurfaceResources &surface, Extent size, size_t lightCount)
{
	if (lightCount <= 8)
		return graph.resource({"light masks", Kind::buffer, Format::none, 4, true});
	unsigned columns = (size.width + 31) / 32, rows = (size.height + 31) / 32;
	size_t bytes = size_t(columns) * rows * 8 * ((lightCount + 31) / 32) * sizeof(uint32_t);
	Id masks = graph.resource({"light masks", Kind::buffer, Format::none, bytes});
	Pass clustering{"Light clusters", Job::compute};
	clustering.uses = {{surface.frame, Access::uniform, 0, 0}, {surface.lights, Access::shaderRead, 1, 3}, {masks, Access::shaderWrite, 2, 6}};
	clustering.shaders = {"lights.comp"};
	clustering.count = columns;
	clustering.groupsY = rows;
	clustering.groupsZ = 8;
	graph.pass(std::move(clustering));
	return masks;
}

// 选择产生表面颜色的方法，光栅路径先绘制三角形编号，路径追踪直接从相机发射射线
void addLighting(FrameGraph &graph, Upload &upload, const Scene &scene, const SurfaceResources &surface, Mode mode, Extent size)
{
	std::vector<Use> shading = {
		{surface.frame, Access::uniform, 0, 0},
		{surface.vertices, Access::shaderRead, 1, 0},
		{surface.transforms, Access::shaderRead, 1, 6},
		{surface.materials, Access::shaderRead, 1, 2},
		{surface.texels, Access::shaderRead, 1, 5},
		{surface.lights, Access::shaderRead, 1, 3},
		{surface.weights, Access::shaderRead, 3, 0},
		{surface.radiance, Access::shaderWrite, 2, 1},
	};

	if (mode != Mode::raster) {
		addRayScene(graph, upload, scene, shading);
	}
	if (mode == Mode::path) {
		Pass tracing{"Path tracing", Job::trace, shading, {"path.rgen", "surface.rchit", "sky.rmiss"}};
		if (scene.hasMasks)
			tracing.shaders.push_back("mask.rahit");
		graph.pass(std::move(tracing));
		return;
	}

	std::string shader = "hybrid.comp";
	if (mode == Mode::raster) {
		Id shadow = addShadow(graph, upload, surface, scene);
		shading.push_back({shadow, Access::sample, 2, 3});
		shader = "resolve.comp";
	}
	Id visibility = addVisibility(graph, upload, scene, surface);
	shading.push_back({visibility, Access::shaderRead, 2, 0});
	shading.push_back({addLightClusters(graph, surface, size, scene.lights.size()), Access::shaderRead, 2, 6});
	graph.pass({"Material and lighting", Job::compute, shading, {shader}});
}

// 将体积介质沿视线产生和吸收的光叠加到已有的表面颜色上，返回合成图像的编号
Id addVolume(FrameGraph &graph, const SurfaceResources &surface)
{
	Id composite = addImage(graph, "volume composite", Format::hdr);
	Pass volume{"Neural volume", Job::compute};
	volume.uses = {
		{surface.frame, Access::uniform, 0, 0},
		{surface.weights, Access::shaderRead, 3, 0},
		{surface.radiance, Access::shaderRead, 2, 1},
		{composite, Access::shaderWrite, 2, 2},
	};
	volume.shaders = {"volume.comp"};
	graph.pass(std::move(volume));
	return composite;
}

// 将所有透明层的颜色和消光量分别累加，随后按剩余透光比例与体积和不透明背景合成
Id addTransparency(FrameGraph &graph, Upload &upload, const Scene &scene, const SurfaceResources &surface, Id background)
{
	Id layers = addImage(graph, "transparent layers", Format::hdr);
	Id commands = importBuffer(graph, upload, "transparent draws", scene.transparentDraws);
	Pass drawing{"Transparent surfaces", Job::raster};
	drawing.uses = {
		{surface.frame, Access::uniform, 0, 0},
		{surface.vertices, Access::shaderRead, 1, 0},
		{surface.transforms, Access::shaderRead, 1, 6},
		{surface.materials, Access::shaderRead, 1, 2},
		{surface.lights, Access::shaderRead, 1, 3},
		{surface.texels, Access::shaderRead, 1, 5},
		{surface.weights, Access::shaderRead, 3, 0},
		{background, Access::shaderRead, 2, 1},
		{commands, Access::indirect},
		{layers, Access::color},
	};
	drawing.count = unsigned(scene.transparentDraws.size());
	drawing.additiveColor = true;
	drawing.shaders = {"transparent.vert", "transparent.frag"};
	graph.pass(std::move(drawing));

	Id composite = addImage(graph, "transparent composite", Format::hdr);
	Pass blend{"Composite transparency", Job::compute};
	blend.uses = {{background, Access::shaderRead, 2, 1}, {layers, Access::shaderRead, 2, 2}, {composite, Access::shaderWrite, 2, 3}};
	blend.shaders = {"transparent.comp"};
	graph.pass(std::move(blend));
	return composite;
}

// 在较小的图像上计算明亮区域周围的柔光，再将柔光合回线性亮度图，供后续曝光与跨帧累积使用
Id addBloom(FrameGraph &graph, Id frame, Id radiance)
{
	Id glow = graph.resource({"highlight glow", Kind::texture, Format::hdr, 0, false, false, 8});
	Pass gather{"Spread highlights", Job::compute};
	gather.uses = {{radiance, Access::shaderRead, 2, 0}, {glow, Access::shaderWrite, 2, 1}};
	gather.shaders = {"bloom.comp"};
	gather.pixelsPerGroup = 64;
	graph.pass(std::move(gather));

	Id composite = addImage(graph, "radiance with glow", Format::hdr);
	Pass merge{"Composite highlights", Job::compute};
	merge.uses = {{frame, Access::uniform, 0, 0}, {radiance, Access::shaderRead, 2, 0},
				  {glow, Access::shaderRead, 2, 1}, {composite, Access::shaderWrite, 2, 2}};
	merge.shaders = {"compositeBloom.comp"};
	graph.pass(std::move(merge));
	return composite;
}

// 先将当前帧与上一帧的颜色对齐，再把结果与表面距离保存到下一帧使用的历史图像
Id addToneMapping(FrameGraph &graph, Id frame, Id radiance, bool temporal)
{
	Id display = addImage(graph, "display", Format::rgba);
	Id source = radiance;
	Pass tone{"Tone mapping", Job::compute};
	if (temporal) {
		Id history = addImage(graph, "history", Format::hdr, true);
		source = addImage(graph, "accumulated radiance", Format::hdr);
		Pass accumulation{"Temporal accumulation", Job::compute};
		accumulation.uses = {
			{frame, Access::uniform, 0, 0},
			{radiance, Access::shaderRead, 2, 1},
			{history, Access::shaderRead, 2, 3},
			{source, Access::shaderWrite, 2, 2},
		};
		accumulation.shaders = {"temporal.comp"};
		graph.pass(std::move(accumulation));
		tone.uses.push_back({history, Access::shaderWrite, 2, 3});
	}
	tone.uses.push_back({frame, Access::uniform, 0, 0});
	tone.uses.push_back({source, Access::shaderRead, 2, 1});
	tone.uses.push_back({display, Access::shaderWrite, 2, 2});
	tone.shaders = {temporal ? "storeTone.comp" : "tone.comp"};
	graph.pass(std::move(tone));
	return display;
}

// 将选中的图像缩小到最长边五百一十二像素，按像素类型选择深度、编号或颜色的显示方式
std::optional<Id> addPreview(FrameGraph &graph, const std::string &name, Extent size)
{
	auto source = graph.findTexture(name);
	if (!source)
		return {};
	Format format = graph.describe(*source).format;
	unsigned divisor = (std::max(size.width, size.height) + 511) / 512;
	Id image = graph.resource({"viewer preview", Kind::texture, Format::rgba, 0, false, false, divisor});
	Pass preview{"Resource preview", Job::compute};
	preview.uses = {{*source, Access::sample, 2, 0}, {image, Access::shaderWrite, 2, 1}};
	preview.shaders = {"previewColor.comp"};
	if (format == Format::id)
		preview.shaders = {"previewIds.comp"};
	if (format == Format::depth || format == Format::tileDepth)
		preview.shaders = {"previewDepth.comp"};
	if (format == Format::hdr)
		preview.shaders = {"previewLight.comp"};
	preview.pixelsPerGroup = divisor * 8;
	graph.pass(std::move(preview));
	return image;
}

// 准备将图像复制回主机内存的步骤，有窗口时还需要将图像交给窗口系统显示
void addOutputs(FrameGraph &graph, Id display, Extent size, bool window, const std::string &previewName)
{
	size_t byteCount = size_t(size.width) * size.height * 4;
	Id readback = graph.resource({"readback", Kind::buffer, Format::none, byteCount});
	graph.pass({"Capture", Job::capture, {{display, Access::copySource}, {readback, Access::copyDestination}}, {}, 0, true});

	if (window) {
		Id swapImage = graph.resource({"swap", Kind::swap, Format::none, 0, true});
		graph.pass({"Display", Job::blit, {{display, Access::copySource}, {swapImage, Access::copyDestination}}});
		Pass overlay{"Viewer overlay", Job::overlay};
		overlay.uses = {{swapImage, Access::colorUpdate}};
		if (auto preview = addPreview(graph, previewName, size))
			overlay.uses.push_back({*preview, Access::sample});
		graph.pass(std::move(overlay));
		graph.pass({"Present", Job::present, {{swapImage, Access::present}}, {}, 0, true});
	}
}
} // namespace

// 按当前渲染设置组合各个步骤，返回执行计划以及创建场景资源所需的数据
Recipe compose(const Scene &scene, Extent size, const Settings &settings, bool window)
{
	FrameGraph graph;
	Upload upload;
	SurfaceResources surface{
		graph.resource({"frame", Kind::buffer, Format::none, sizeof(Frame), true}),
		importBuffer(graph, upload, "vertices", scene.vertices),
		importBuffer(graph, upload, "instance transforms", scene.transforms),
		importBuffer(graph, upload, "materials", scene.materials),
		importBuffer(graph, upload, "texture pixels", scene.texels),
		importBuffer(graph, upload, "lights", scene.lights),
		importBuffer(graph, upload, "weights", scene.weights, Kind::tensor),
		addImage(graph, "radiance", Format::hdr),
	};

	if (settings.inference == "cuda" || settings.inference == "cuda-staging") {
		constexpr unsigned items = 2 * 32 * 32 * 32;
		upload.external = {"weights", "bake.ptx", "bakeNetwork", (136 + items * 4) * sizeof(float), items, settings.inference == "cuda-staging"};
	}
	if (scene.meshes.empty()) {
		graph.pass({"Sky", Job::compute, {{surface.frame, Access::uniform, 0, 0}, {surface.texels, Access::shaderRead, 1, 5},
										 {surface.radiance, Access::shaderWrite, 2, 1}}, {"sky.comp"}});
	}
	else {
		addLighting(graph, upload, scene, surface, settings.mode, size);
	}
	Id radiance = surface.radiance;
	if (settings.volume) {
		radiance = addVolume(graph, surface);
	}
	if (!scene.transparentDraws.empty())
		radiance = addTransparency(graph, upload, scene, surface, radiance);
	if (scene.bloom)
		radiance = addBloom(graph, surface.frame, radiance);
	Id display = addToneMapping(graph, surface.frame, radiance, settings.temporal);
	addOutputs(graph, display, size, window, settings.preview);
	return {graph.compile({display}), std::move(upload)};
}
} // namespace dragon

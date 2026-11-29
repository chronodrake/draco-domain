#include <algorithm>
#include "application.hpp"
#include <imgui.h>
#include <imgui_impl_sdl3.h>

namespace dragon {
namespace {
// 把面板的渲染模式和材质参数写入下一帧的快照，渲染线程会在帧边界读取
void editParameters(View &view)
{
	const char *modes[]{"Raster", "Ray queries", "Path tracing"};
	int selected = static_cast<int>(view.mode);
	if (ImGui::Combo("Mode", &selected, modes, 3))
		view.mode = static_cast<Mode>(selected);
	for (const ParameterSpec &spec : parameterSpecs) {
		ImGui::SliderFloat(spec.label, &(view.parameters.*spec.member), spec.minimum, spec.maximum, "%.2f");
	}
	ImGui::Checkbox("Accumulate frames", &view.temporal);
	if (view.mode != Mode::path) {
		const char *views[]{"Shaded", "Normals", "Triangle IDs"};
		int debug = static_cast<int>(view.debug);
		if (ImGui::Combo("View", &debug, views, 3))
			view.debug = static_cast<uint32_t>(debug);
	}
}

// 列出当前渲染方式可预览的纹理，在面板可用宽度内保留图像原始宽高比
void showResources(WindowState &shared)
{
	const char *selection = shared.view.preview.empty() ? "Choose an image" : shared.view.preview.c_str();
	if (ImGui::BeginCombo("Preview", selection)) {
		if (ImGui::Selectable("None", shared.view.preview.empty()))
			shared.view.preview.clear();
		for (const auto &name : shared.textures)
			if (ImGui::Selectable(name.c_str(), name == shared.view.preview))
				shared.view.preview = name;
		ImGui::EndCombo();
	}
	if (shared.overlay.preview) {
		float width = std::min(ImGui::GetContentRegionAvail().x, float(shared.overlay.previewWidth));
		float height = width * shared.overlay.previewHeight / shared.overlay.previewWidth;
		ImGui::Image(shared.overlay.preview, ImVec2(width, height));
	}
	for (const auto &name : shared.resources)
		ImGui::TextUnformatted(name.c_str());
}

// 显示最近一帧的显卡步骤耗时，测量结果由渲染线程从时间戳查询中读回
void showTimes(const std::vector<Sample> &samples)
{
	if (!ImGui::BeginTable("Pass timings", 2, ImGuiTableFlags_SizingStretchProp))
		return;
	for (const auto &sample : samples) {
		ImGui::TableNextRow();
		ImGui::TableNextColumn();
		ImGui::TextUnformatted(sample.pass.c_str());
		ImGui::TableNextColumn();
		ImGui::Text("%.3f ms", sample.milliseconds);
	}
	ImGui::EndTable();
}
} // namespace

// 主线程生成参数与性能控件，渲染线程正在读取界面时保留上一份绘制结果
void updatePanel(WindowState &shared)
{
	std::unique_lock overlayLock(shared.overlay.mutex, std::try_to_lock);
	if (!overlayLock.owns_lock() || !shared.overlay.deviceReady)
		return;
	ImGui_ImplSDL3_NewFrame();
	ImGui::NewFrame();
	if (!shared.panelVisible) {
		ImGui::Render();
		shared.overlay.hasDrawData = true;
		return;
	}
	ImGui::SetNextWindowPos(ImVec2(14, 14), ImGuiCond_FirstUseEver);
	ImGui::SetNextWindowSize(ImVec2(310, 0), ImGuiCond_FirstUseEver);
	if (ImGui::Begin("Renderer")) {
		std::lock_guard lock(shared.mutex);
		ImGui::TextUnformatted(shared.gpu.c_str());
		if (!shared.assetMessage.empty())
			ImGui::TextWrapped("%s", shared.assetMessage.c_str());
		if (ImGui::CollapsingHeader("Parameters", ImGuiTreeNodeFlags_DefaultOpen))
			editParameters(shared.view);
		if (ImGui::CollapsingHeader("Scene")) {
			ImGui::Text("%u triangles", shared.triangles);
			ImGui::Text("%u meshlets", shared.clusters);
			ImGui::BeginChild("Scene objects", ImVec2(0, 120));
			ImGuiListClipper clipper;
			clipper.Begin(static_cast<int>(shared.objects.size()));
			while (clipper.Step()) {
				for (int index = clipper.DisplayStart; index < clipper.DisplayEnd; ++index)
					ImGui::TextUnformatted(shared.objects[index].c_str());
			}
			ImGui::EndChild();
		}
		if (ImGui::CollapsingHeader("Frame graph")) {
			for (const auto &pass : shared.passes)
				ImGui::TextUnformatted(pass.c_str());
		}
		if (ImGui::CollapsingHeader("Resources"))
			showResources(shared);
		if (ImGui::CollapsingHeader("GPU timings"))
			showTimes(shared.times);
	}
	ImGui::End();
	ImGui::Render();
	shared.overlay.hasDrawData = true;
}
} // namespace dragon

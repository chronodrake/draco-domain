#include "graph.hpp"

#include <algorithm>
#include <functional>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>

namespace dragon {
namespace {

// 每项资源只有一个最近写入者，读取者则可能有多个
// 后续步骤改写资源之前，需要等待这些读取者用完旧内容
struct ResourceUsers {
	int lastWriter = -1;
	std::vector<Id> readers;
};

// 为一个步骤登记前置步骤，同一个前置步骤只计一次
void addDependency(std::vector<Id> &dependencies, Id predecessor)
{
	if (std::ranges::find(dependencies, predecessor) == dependencies.end()) {
		dependencies.push_back(predecessor);
	}
}

// 依据资源类型检查访问用途，例如深度图可以作为深度附件，普通缓冲则不能
bool compatibleUse(const Resource &resource, Access access)
{
	bool buffer = resource.kind == Kind::buffer || resource.kind == Kind::tensor;
	bool image = resource.kind == Kind::texture || resource.kind == Kind::swap;
	switch (access) {
		case Access::uniform:
		case Access::vertexRead:
		case Access::indirect:
		case Access::hostRead:
			return buffer;
		case Access::accelerationWrite:
		case Access::accelerationRead:
			return resource.kind == Kind::acceleration;
		case Access::present:
			return resource.kind == Kind::swap;
		case Access::depth:
			return image && resource.format == Format::depth;
		case Access::color:
		case Access::colorUpdate:
			return image && resource.format != Format::depth;
		case Access::sample:
			return resource.kind == Kind::texture;
		default:
			return buffer || image;
	}
}

// 检查当前步骤引用的资源编号，以及着色器用来查找资源的组号和绑定位置
void checkUses(const Pass &pass, const std::vector<Resource> &resources)
{
	std::set<Id> usedResources;
	std::set<std::pair<int, int>> usedBindings;

	for (const Use &use : pass.uses) {
		if (use.id >= resources.size() || !usedResources.insert(use.id).second) {
			throw std::invalid_argument("Invalid resource use in " + pass.name);
		}

		if (!compatibleUse(resources[use.id], use.access))
			throw std::invalid_argument("Incompatible access to " + resources[use.id].name + " in " + pass.name);
		if (use.set < 0) {
			continue; // 复制和呈现等操作可以直接使用资源
		}
		if (use.set > 3 || use.binding < 0 || !usedBindings.emplace(use.set, use.binding).second) {
			throw std::invalid_argument("Invalid binding in " + pass.name);
		}
	}
}

// 记录步骤之间的两类关系
// producers 保留当前结果依赖的生产者，parents 还包含保护旧数据所需的执行顺序
void collectDependencies(Plan &plan, std::vector<std::vector<Id>> &producers)
{
	std::vector<ResourceUsers> users(plan.resources.size());

	for (Id passIndex = 0; passIndex < plan.passes.size(); ++passIndex) {
		const Pass &pass = plan.passes[passIndex];
		checkUses(pass, plan.resources);

		for (Id predecessor : pass.after) {
			if (predecessor >= plan.passes.size()) {
				throw std::invalid_argument("Unknown predecessor for " + pass.name);
			}
			addDependency(producers[passIndex], predecessor);
		}

		for (const Use &use : pass.uses) {
			const Resource &resource = plan.resources[use.id];
			ResourceUsers &previous = users[use.id];

			bool needsOldValue = !writes(use.access) || use.access == Access::shaderUpdate || use.access == Access::colorUpdate;
			if (needsOldValue) {
				if (previous.lastWriter >= 0) {
					addDependency(producers[passIndex], static_cast<Id>(previous.lastWriter));
				}
				else if (!resource.imported && !resource.history) {
					throw std::invalid_argument("Read before write: " + resource.name + " in " + pass.name);
				}
			}

			if (!writes(use.access)) {
				previous.readers.push_back(passIndex);
				continue;
			}

			if (previous.lastWriter >= 0) {
				addDependency(plan.parents[passIndex], static_cast<Id>(previous.lastWriter));
			}
			for (Id reader : previous.readers) {
				addDependency(plan.parents[passIndex], reader);
			}
			previous.readers.clear();
			previous.lastWriter = static_cast<int>(passIndex);
		}

		for (Id producer : producers[passIndex]) {
			addDependency(plan.parents[passIndex], producer);
		}
	}
}

// 将依赖关系排成执行顺序，多个步骤同时就绪时优先选择先声明的步骤
std::vector<Id> orderPasses(const Plan &plan)
{
	std::vector<std::vector<Id>> children(plan.passes.size());
	std::vector<size_t> waiting(plan.passes.size());
	std::priority_queue<Id, std::vector<Id>, std::greater<>> ready;

	for (Id passIndex = 0; passIndex < plan.passes.size(); ++passIndex) {
		waiting[passIndex] = plan.parents[passIndex].size();
		if (waiting[passIndex] == 0) {
			ready.push(passIndex);
		}
		for (Id parent : plan.parents[passIndex]) {
			children[parent].push_back(passIndex);
		}
	}

	std::vector<Id> order;
	while (!ready.empty()) {
		Id next = ready.top();
		ready.pop();
		order.push_back(next);
		for (Id child : children[next]) {
			--waiting[child];
			if (waiting[child] == 0) {
				ready.push(child);
			}
		}
	}

	for (Id passIndex = 0; passIndex < waiting.size(); ++passIndex) {
		if (waiting[passIndex] != 0) {
			throw std::invalid_argument("Dependency cycle prevents scheduling " + plan.passes[passIndex].name);
		}
	}
	return order;
}

// 从最终图像、跨帧数据和显式保留的步骤开始，沿数据来源向前寻找必须执行的步骤
std::vector<bool> findRequiredPasses(const Plan &plan, const std::vector<Id> &outputs,
									 const std::vector<Id> &order, const std::vector<std::vector<Id>> &producers)
{
	std::vector<bool> required(plan.passes.size());
	std::vector<int> lastWriter(plan.resources.size(), -1);

	for (Id passIndex = 0; passIndex < plan.passes.size(); ++passIndex) {
		const Pass &pass = plan.passes[passIndex];
		required[passIndex] = pass.keep;
		for (const Use &use : pass.uses) {
			if (writes(use.access)) {
				lastWriter[use.id] = static_cast<int>(passIndex);
				if (plan.resources[use.id].history) {
					required[passIndex] = true;
				}
			}
		}
	}

	for (Id output : outputs) {
		if (output >= lastWriter.size() || lastWriter[output] < 0) {
			throw std::invalid_argument("Missing output producer");
		}
		required[lastWriter[output]] = true;
	}
	for (auto step = order.rbegin(); step != order.rend(); ++step) {
		if (required[*step]) {
			for (Id producer : producers[*step]) {
				required[producer] = true;
			}
		}
	}
	return required;
}
// 为格式和用途一致的临时纹理寻找已经用完的物理图像，跨队列和跨帧资源保留独立存储
void assignTextures(Plan &plan, const std::vector<Id> &outputs)
{
	size_t count = plan.resources.size();
	std::vector<bool> independent(count);
	std::vector<unsigned> usages(count);
	std::vector<int> busyUntil(count, -1);
	for (const Step &step : plan.steps) {
		for (const Use &use : step.transitions) {
			Access usage = use.access;
			if (usage == Access::shaderWrite || usage == Access::shaderUpdate)
				usage = Access::shaderRead;
			usages[use.id] |= 1u << static_cast<unsigned>(usage);
			if (plan.passes[step.pass].independentCompute)
				independent[use.id] = true;
		}
	}
	for (Id output : outputs)
		independent[output] = true;

	plan.textureOwners.resize(count);
	for (Id index = 0; index < count; ++index) {
		plan.textureOwners[index] = index;
		const Resource &resource = plan.resources[index];
		if (resource.kind != Kind::texture || resource.imported || resource.history ||
			independent[index] || plan.lives[index].first < 0)
			continue;

		for (Id owner = 0; owner < index; ++owner) {
			if (busyUntil[owner] < 0 || busyUntil[owner] >= plan.lives[index].first)
				continue;
			const Resource &candidate = plan.resources[owner];
			if (resource.format == candidate.format && resource.divisor == candidate.divisor && usages[index] == usages[owner]) {
				plan.textureOwners[index] = owner;
				break;
			}
		}
		busyUntil[plan.textureOwners[index]] = plan.lives[index].last;
	}
}
} // namespace

// 判断一次资源访问是否会修改内容，帧图据此寻找每份数据的生产者
bool writes(Access access)
{
	switch (access) {
		case Access::accelerationWrite:
		case Access::shaderWrite:
		case Access::shaderUpdate:
		case Access::colorUpdate:
		case Access::color:
		case Access::depth:
		case Access::copyDestination:
			return true;
		default:
			return false;
	}
}

// 登记资源并返回编号，后续步骤用这个编号引用同一块内存或图像
Id FrameGraph::resource(Resource description)
{
	if (description.name.empty()) {
		throw std::invalid_argument("Resource needs a name");
	}
	for (const Resource &existing : this->resources) {
		if (existing.name == description.name) {
			throw std::invalid_argument("Duplicate resource: " + description.name);
		}
	}
	this->resources.push_back(std::move(description));
	return static_cast<Id>(this->resources.size() - 1);
}

// 登记一个渲染步骤，返回的编号可用于声明步骤之间的显式依赖
Id FrameGraph::pass(Pass description)
{
	if (description.name.empty()) {
		throw std::invalid_argument("Pass needs a name");
	}
	for (const Pass &existing : this->passes) {
		if (existing.name == description.name) {
			throw std::invalid_argument("Duplicate pass: " + description.name);
		}
	}
	this->passes.push_back(std::move(description));
	return static_cast<Id>(this->passes.size() - 1);
}

// 从本次声明的资源中找到指定纹理，渲染模式切换后旧纹理名称可以自然失效
std::optional<Id> FrameGraph::findTexture(const std::string &name) const
{
	for (Id index = 0; index < this->resources.size(); ++index)
		if (this->resources[index].kind == Kind::texture && this->resources[index].name == name)
			return index;
	return {};
}

// 返回指定编号的资源说明，越界编号会在访问执行计划之前报告
const Resource &FrameGraph::describe(Id id) const
{
	return this->resources.at(id);
}

// 根据目标资源编排一帧的工作，记录保留步骤的执行顺序和每项资源的使用区间
Plan FrameGraph::compile(const std::vector<Id> &outputs) const
{
	Plan plan{this->resources, this->passes};
	plan.lives.resize(this->resources.size());
	plan.parents.resize(this->passes.size());

	std::vector<std::vector<Id>> producers(this->passes.size());
	collectDependencies(plan, producers);
	const auto order = orderPasses(plan);
	const auto required = findRequiredPasses(plan, outputs, order, producers);

	for (Id passIndex : order) {
		if (!required[passIndex]) {
			continue;
		}
		int position = static_cast<int>(plan.steps.size());
		const Pass &pass = plan.passes[passIndex];
		for (const Use &use : pass.uses) {
			Life &life = plan.lives[use.id];
			if (life.first < 0) {
				life.first = position;
			}
			life.last = position;
		}
		plan.steps.push_back({passIndex, pass.uses});
	}
	assignTextures(plan, outputs);
	return plan;
}

// 输出 Graphviz 可以绘制的依赖图，每条箭头从前置步骤指向使用它的步骤
std::string Plan::dot() const
{
	std::ostringstream output;
	std::set<Id> included;
	output << "digraph Frame {\n";
	for (const Step &step : this->steps) {
		included.insert(step.pass);
		output << "p" << step.pass << " [label=\"" << this->passes[step.pass].name << "\"];\n";
		for (Id parent : this->parents[step.pass]) {
			if (included.contains(parent)) {
				output << "p" << parent << " -> p" << step.pass << ";\n";
			}
		}
	}
	output << "}\n";
	return output.str();
}
} // namespace dragon

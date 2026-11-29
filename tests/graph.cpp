#include "foundation/graph.hpp"
#include <iostream>
#include <stdexcept>

namespace {
// 将检查失败转换成测试进程的错误信息，发布构建也会执行全部检查
void require(bool condition, const char *reason)
{
	if (!condition)
		throw std::runtime_error(reason);
}

// 检查最终输出保留所需的生产者，并剔除只产生无用中间结果的步骤
void checkDependencies()
{
	using namespace dragon;
	FrameGraph graph;
	auto source = graph.resource({"source", Kind::buffer});
	auto unused = graph.resource({"unused", Kind::buffer});
	auto output = graph.resource({"output", Kind::buffer});
	graph.pass({"Write source", Job::compute, {{source, Access::shaderWrite}}});
	graph.pass({"Unused", Job::compute, {{unused, Access::shaderWrite}}});
	graph.pass({"Produce output", Job::compute, {{source, Access::shaderRead}, {output, Access::shaderWrite}}});
	auto plan = graph.compile({output});
	require(plan.steps.size() == 2 && plan.steps[1].pass == 2, "Unexpected execution order");
	require(plan.lives[source].first == 0 && plan.lives[source].last == 1, "Incorrect source lifetime");
	require(plan.dot().find("Unused") == std::string::npos, "Dead pass in graph output");
}

// 同一张临时图像可在旧内容用完后再次写入，输出和跨帧保存的内容始终拥有独立存储
void checkTextureReuse()
{
	using namespace dragon;
	FrameGraph graph;
	Id first = graph.resource({"first", Kind::texture, Format::hdr});
	Id intermediate = graph.resource({"middle", Kind::texture, Format::hdr});
	Id last = graph.resource({"last", Kind::texture, Format::hdr});
	Id history = graph.resource({"history", Kind::texture, Format::hdr, 0, false, true});
	graph.pass({"First", Job::compute, {{first, Access::shaderWrite}}});
	graph.pass({"Middle", Job::compute, {{first, Access::shaderRead}, {intermediate, Access::shaderWrite}}});
	graph.pass({"Last", Job::compute, {{intermediate, Access::shaderRead}, {last, Access::shaderWrite}}});
	graph.pass({"Remember", Job::compute, {{last, Access::shaderRead}, {history, Access::shaderWrite}}});
	auto plan = graph.compile({history});
	require(plan.textureOwners[last] == first, "Disjoint texture lifetimes should reuse storage");
	require(plan.textureOwners[intermediate] == intermediate && plan.textureOwners[history] == history, "Overlapping or persistent texture reused");
}

// 验证声明了循环依赖或读取未初始化数据时，编译阶段会拒绝该计划
void checkInvalidGraphs()
{
	using namespace dragon;
	FrameGraph graph;
	auto image = graph.resource({"image", Kind::texture});
	graph.pass({"Read", Job::compute, {{image, Access::shaderRead}}});
	try {
		graph.compile({});
	}
	catch (const std::invalid_argument &) {
		FrameGraph cycle;
		cycle.pass({"First", Job::compute, {}, {}, 0, true, {1}});
		cycle.pass({"Second", Job::compute, {}, {}, 0, true, {0}});
		try {
			cycle.compile({});
		}
		catch (const std::invalid_argument &) {
			return;
		}
		throw std::runtime_error("Dependency cycle was accepted");
	}
	throw std::runtime_error("Uninitialized read was accepted");
}
} // namespace

// 执行帧图检查并将结果返回给 CTest
int main()
{
	try {
		checkDependencies();
		checkTextureReuse();
		checkInvalidGraphs();
		return 0;
	}
	catch (const std::exception &error) {
		std::cerr << error.what() << '\n';
		return 1;
	}
}

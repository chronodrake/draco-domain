#include "physics.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace dragon {
namespace {
struct PoseHistory {
	BodyPose previous, current, target;
};
class EmptyWorld final : public IPhysicsWorld {
  public:
	// 将刚体的前一姿态、当前姿态与目标姿态初始化为相同值
	BodyHandle createBody(const BodyDescription &body) override
	{
		BodyHandle handle = this->next++;
		this->bodies.emplace(handle, PoseHistory{body.pose, body.pose, body.pose});
		return handle;
	}

	// 删除指定编号的姿态记录，报告调用者仍在使用的过期编号
	void destroyBody(BodyHandle body) override
	{
		if (!this->bodies.erase(body))
			throw std::out_of_range("Unknown physics body");
	}

	// 保存外部提供的目标姿态，正在读取的模拟快照保持可用
	void setPose(BodyHandle body, const BodyPose &pose) override
	{
		this->bodies.at(body).target = pose;
	}

	// 交换前后两个时间步的姿态，空后端只应用外部提供的目标变换
	void step(float seconds) override
	{
		if (!std::isfinite(seconds) || seconds <= 0)
			throw std::invalid_argument("Invalid physics step");
		for (auto &entry : this->bodies) {
			auto &poses = entry.second;
			poses.previous = poses.current;
			poses.current = poses.target;
		}
	}

	// 对位置作线性插值，对旋转作球面插值，按刚体编号稳定输出
	std::vector<BodyTransform> transforms(float fraction) const override
	{
		std::vector<BodyTransform> result;
		float amount = std::clamp(fraction, 0.f, 1.f);
		for (const auto &[body, poses] : this->bodies) {
			result.push_back({body, {
										glm::mix(poses.previous.position, poses.current.position, amount),
										glm::slerp(poses.previous.rotation, poses.current.rotation, amount),
									}});
		}
		return result;
	}

	// 空后端未生成接触事件，返回空的事件集合
	std::vector<Contact> drainEvents() override
	{
		return {};
	}

	// 空后端没有碰撞空间索引，任何射线的查询结果均为未命中
	bool raycast(const PhysicsRay &, PhysicsHit &) const override
	{
		return false;
	}

	// 空后端没有接触点或求解器状态需要绘制
	std::vector<DebugLine> debugLines() const override
	{
		return {};
	}

  private:
	BodyHandle next = 1;
	std::map<BodyHandle, PoseHistory> bodies;
};
} // namespace

// 创建只管理姿态的物理世界，应用层可用相同接口替换为带碰撞求解器的实现
std::unique_ptr<IPhysicsWorld> makePhysicsWorld()
{
	return std::make_unique<EmptyWorld>();
}

// 检查固定步长是否为有效的秒数
PhysicsClock::PhysicsClock(double interval)
	: interval(interval)
{
	if (!std::isfinite(interval) || interval <= 0)
		throw std::invalid_argument("Invalid fixed interval");
}

// 将不均匀的帧间隔拆成固定步长，未用完的时间累计到下一帧
float PhysicsClock::advance(IPhysicsWorld &world, double seconds)
{
	if (!std::isfinite(seconds) || seconds < 0)
		throw std::invalid_argument("Invalid elapsed time");
	this->remainder += seconds;
	while (this->remainder >= this->interval) {
		world.step(static_cast<float>(this->interval));
		this->remainder -= this->interval;
	}
	return static_cast<float>(this->remainder / this->interval);
}
} // namespace dragon

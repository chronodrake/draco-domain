#pragma once

#include <cstdint>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <memory>
#include <vector>

namespace dragon {
using BodyHandle = uint64_t;
struct BodyPose {
	glm::vec3 position{};
	glm::quat rotation{1, 0, 0, 0};
};
enum class BodyType { fixed,
					  kinematic,
					  dynamic,
};
enum class BodyShape { box,
					   sphere,
};
struct BodyDescription {
	BodyPose pose;
	BodyType type = BodyType::fixed;
	BodyShape shape = BodyShape::box;
	glm::vec3 halfSize{.5f};
	float mass = 1, friction = .5f, restitution = 0;
	uint32_t collisionMask = UINT32_MAX;
};
struct BodyTransform {
	BodyHandle body;
	BodyPose pose;
};
struct Contact {
	BodyHandle first, second;
	glm::vec3 point, normal;
};
struct PhysicsRay {
	glm::vec3 origin, direction;
	float distance;
	uint32_t mask;
};
struct PhysicsHit {
	BodyHandle body;
	glm::vec3 point, normal;
	float distance;
};
struct DebugLine {
	glm::vec3 start, end, color;
};

class IPhysicsWorld {
  public:
	// 通过基类释放实际的物理世界及其持有的刚体
	virtual ~IPhysicsWorld() = default;
	// 创建刚体并返回唯一编号，场景通过编号关联渲染实例
	virtual BodyHandle createBody(const BodyDescription &body) = 0;
	// 移除指定刚体，旧编号随后失效
	virtual void destroyBody(BodyHandle body) = 0;
	// 为下一次固定时间步设置外部驱动的姿态
	virtual void setPose(BodyHandle body, const BodyPose &pose) = 0;
	// 将物理世界推进一个给定长度的固定时间步，单位为秒
	virtual void step(float seconds) = 0;
	// 在相邻两次模拟结果之间插值，输出供渲染读取的姿态
	virtual std::vector<BodyTransform> transforms(float fraction) const = 0;
	// 取出上次读取之后产生的碰撞事件并清空事件队列
	virtual std::vector<Contact> drainEvents() = 0;
	// 沿射线查找最近的碰撞，成功时写入命中记录
	virtual bool raycast(const PhysicsRay &ray, PhysicsHit &hit) const = 0;
	// 获取用于显示碰撞形状或接触点的调试线段
	virtual std::vector<DebugLine> debugLines() const = 0;
};

// 创建保存刚体姿态的空后端，供场景尚未接入物理求解器时使用
std::unique_ptr<IPhysicsWorld> makePhysicsWorld();

class PhysicsClock {
  public:
	// 设置固定模拟步长，单位为秒
	explicit PhysicsClock(double interval = 1. / 60.);
	// 累加真实经过的时间，推进整数个固定步并返回剩余时间所对应的插值比例
	float advance(IPhysicsWorld &world, double seconds);

  private:
	double interval;
	double remainder = 0;
};
} // namespace dragon

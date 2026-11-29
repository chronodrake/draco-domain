#include "data/physics.hpp"
#include <cmath>
#include <stdexcept>

// 检查固定步长、插值、刚体销毁和空后端的查询结果
int main()
{
	auto world = dragon::makePhysicsWorld();
	auto body = world->createBody({});
	dragon::BodyPose target;
	target.position = {4, 0, 0};
	world->setPose(body, target);
	dragon::PhysicsClock clock(.25);
	float fraction = clock.advance(*world, .375);
	auto poses = world->transforms(fraction);
	if (poses.size() != 1 || std::abs(poses[0].pose.position.x - 2) > 1e-5f)
		return 1;

	dragon::PhysicsHit hit{};
	if (world->raycast({{0, 0, 0}, {1, 0, 0}, 10, UINT32_MAX}, hit))
		return 1;
	if (!world->drainEvents().empty() || !world->debugLines().empty())
		return 1;
	world->destroyBody(body);
	if (!world->transforms(0).empty())
		return 1;
	try {
		world->setPose(body, target);
	}
	catch (const std::out_of_range &) {
		return 0;
	}
	return 1;
}

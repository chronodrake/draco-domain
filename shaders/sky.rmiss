#version 460
#extension GL_EXT_ray_tracing : require
layout(location = 0) rayPayloadInEXT vec4 payload;

// 将距离标记为负值，让发射射线的程序识别未命中场景的情况
void main()
{
	payload.w = -1.;
}

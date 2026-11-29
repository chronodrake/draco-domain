#version 460
#extension GL_EXT_ray_tracing : require
layout(location = 0) rayPayloadInEXT vec4 payload;
hitAttributeEXT vec2 bary;

// 将最近交点的距离、三角形编号和顶点权重写回发射射线的程序
void main()
{
	payload = vec4(bary, uintBitsToFloat(uint(gl_InstanceCustomIndexEXT + gl_PrimitiveID)), gl_HitTEXT);
}

#include "material.glsl"
layout(location = 0) flat in uint triangleNumber;
layout(location = 1) flat in uint materialIndex;
layout(location = 2) in vec4 coordinates;
#ifndef SHADOW
layout(location = 0) out uint visible;
#endif

// 镂空位置使用最远深度，严格小于深度测试会保留该位置原有的背景和阴影
void main()
{
	gl_FragDepth = coversPoint(materials[materialIndex], coordinates) ? gl_FragCoord.z : 1.;
#ifndef SHADOW
	visible = triangleNumber;
#endif
}

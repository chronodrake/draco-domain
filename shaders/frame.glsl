layout(set = 0, binding = 0, std140) uniform Frame
{
	mat4 viewProjection, inverseViewProjection, lightProjection;
	vec4 eye, target;
	uint width, height, frameIndex, seed;
	uint clusterCount, lightCount, sampleCount, debugView;
#include "parameters.glsl"
	float sceneRadius;
	mat4 previousProjection;
	vec4 previousEye;
	uint cameraMoved, fullDetail;
	uvec4 environment;
}
frame;

// 将像素位置反投影到世界坐标，返回从相机指向该像素的单位方向
vec3 viewRay(vec2 pixel)
{
	vec4 worldPoint = frame.inverseViewProjection * vec4(pixel / vec2(uvec2(frame.width, frame.height)) * 2 - 1, 1, 1);
	return normalize(worldPoint.xyz / worldPoint.w - frame.eye.xyz);
}


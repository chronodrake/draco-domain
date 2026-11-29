#include "frame.glsl"
#ifdef MOVING_INSTANCES
#include "vertices.glsl"
#endif

layout(local_size_x = 64) in;
struct Cluster {
	vec4 sphere;
	uvec4 draw;
	vec4 objectSphere;
};
layout(set = 1, binding = 1, std430) readonly buffer Clusters
{
	Cluster clusters[];
};
layout(set = 2, binding = 0, std430) writeonly buffer Commands
{
	uvec4 commands[];
};
layout(r32f, set = 2, binding = 4) uniform readonly image2D coarseDepth;

// 用六个裁剪平面检查包围球，只要球体完全落在任意平面之外就能跳过整块网格
bool insideView(vec4 sphere)
{
	mat4 rows = transpose(frame.viewProjection);
	vec4 planes[6] = vec4[](rows[3] + rows[0], rows[3] - rows[0],
							rows[3] + rows[1], rows[3] - rows[1], rows[2], rows[3] - rows[2]);
	for (int index = 0; index < 6; ++index) {
		if (dot(planes[index], vec4(sphere.xyz, 1)) < -sphere.w * length(planes[index].xyz))
			return false;
	}
	return true;
}

// 计算物体投影后的近似像素直径，小于四十八像素时使用预先简化的三角形
bool useDetailLevel(Cluster cluster)
{
	uint level = cluster.draw.w;
	if (level == 3)
		return false; // 透明表面由独立的混合步骤绘制
	if (frame.fullDetail != 0)
		return level != 2;
	if (level == 0)
		return true;
	vec4 center = frame.viewProjection * vec4(cluster.objectSphere.xyz, 1);
	float focalScale = length(transpose(frame.viewProjection)[1].xyz);
	float diameter = frame.height * focalScale * cluster.objectSphere.w / max(center.w, 0.001);
	if (diameter < 48)
		return level == 2;
	return level == 1;
}

// 投影包围球外接盒的八个角，只有整个投影区域都被旧深度挡住时才能剔除
bool hiddenByDepth(vec4 sphere)
{
	if (frame.frameIndex == 0 || frame.cameraMoved != 0)
		return false;
	vec2 minimum = vec2(1);
	vec2 maximum = vec2(-1);
	float nearest = 1;
	for (int corner = 0; corner < 8; ++corner) {
		vec3 sign = vec3((corner & 1) != 0, (corner & 2) != 0, (corner & 4) != 0) * 2 - 1;
		vec4 clip = frame.viewProjection * vec4(sphere.xyz + sign * sphere.w, 1);
		if (clip.w <= 0 || clip.z <= 0)
			return false;
		vec3 projected = clip.xyz / clip.w;
		minimum = min(minimum, projected.xy);
		maximum = max(maximum, projected.xy);
		nearest = min(nearest, projected.z);
	}
	vec2 size = vec2(frame.width, frame.height);
	ivec2 limit = imageSize(coarseDepth) - 1;
	// 两像素余量覆盖相邻帧的亚像素采样偏移和区域边缘的取整
	ivec2 first = clamp(ivec2(floor(((minimum * 0.5 + 0.5) * size - 2) / 16)), ivec2(0), limit);
	ivec2 last = clamp(ivec2(floor(((maximum * 0.5 + 0.5) * size + 2) / 16)), ivec2(0), limit);
	if (any(greaterThan(last - first, ivec2(4))))
		return false;
	for (int row = first.y; row <= last.y; ++row) {
		for (int column = first.x; column <= last.x; ++column) {
			if (nearest <= imageLoad(coarseDepth, ivec2(column, row)).r + 0.00005)
				return false;
		}
	}
	return true;
}

// 为一个网格块写入绘制命令，顶点数为零时图形管线会跳过该块
void main()
{
	uint index = gl_GlobalInvocationID.x;
	if (index >= frame.clusterCount)
		return;
	Cluster cluster = clusters[index];
#ifdef MOVING_INSTANCES
	float tag = vertices[cluster.draw.x].position.w;
	if (tag >= 2) {
		mat4 transform = instanceTransforms[uint(tag) - 2u];
		cluster.sphere.xyz = (transform * vec4(cluster.sphere.xyz, 1)).xyz;
		cluster.objectSphere.xyz = (transform * vec4(cluster.objectSphere.xyz, 1)).xyz;
	}
#endif
	bool visible = useDetailLevel(cluster) && insideView(cluster.sphere) && !hiddenByDepth(cluster.sphere);
	commands[index] = uvec4(visible ? cluster.draw.y : 0, 1, cluster.draw.x, 0);
}

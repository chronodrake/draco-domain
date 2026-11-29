#include "vertices.glsl"
#include "texture.glsl"

struct Material {
	vec4 color, surface;
	TextureRef colorMap, surfaceMap, normalMap, occlusionMap, emissionMap;
	vec4 emission;
	uint opacity;
	float alphaCutoff, normalScale, occlusionStrength;
};
layout(std430, set = 1, binding = 2) readonly buffer Materials
{
	Material materials[];
};

// 将透明通道与镂空材质的阈值比较，普通表面始终覆盖所在的像素
bool coversPoint(Material material, vec4 coordinates)
{
	if (material.opacity != 2u)
		return true;
	return material.color.a * sampleTexture(material.colorMap, coordinates, false).a >= material.alphaCutoff;
}

// 在射线与三角形的交点处插值纹理坐标，让光追和光栅绘制看见相同的镂空图案
bool coversIntersection(uint triangle, vec2 weights)
{
	uint first = triangle * 3;
	vec4 coordinates = vertices[first].coordinates * (1. - weights.x - weights.y) + vertices[first + 1].coordinates * weights.x + vertices[first + 2].coordinates * weights.y;
	return coversPoint(materials[uint(vertices[first].normal.w)], coordinates);
}

// 由三角形的世界坐标与纹理坐标构建切线方向，将法线纹理中的局部朝向转换到世界空间
vec3 mappedNormal(Material material, vec4 coordinates, Vertex first, Vertex second, Vertex third, vec3 normal)
{
	if (material.normalMap.width == 0)
		return normal;
	vec4 firstDelta = second.coordinates - first.coordinates;
	vec4 secondDelta = third.coordinates - first.coordinates;
	vec2 uvFirst = material.normalMap.coordinateSet == 0 ? firstDelta.xy : firstDelta.zw;
	vec2 uvSecond = material.normalMap.coordinateSet == 0 ? secondDelta.xy : secondDelta.zw;
	float determinant = uvFirst.x * uvSecond.y - uvFirst.y * uvSecond.x;
	if (abs(determinant) < 1e-9)
		return normal;

	vec3 firstEdge = second.position.xyz - first.position.xyz;
	vec3 secondEdge = third.position.xyz - first.position.xyz;
	vec3 tangent = (firstEdge * uvSecond.y - secondEdge * uvFirst.y) / determinant;
	tangent -= normal * dot(tangent, normal);
	if (dot(tangent, tangent) < 1e-12)
		return normal;
	tangent = normalize(tangent);
	vec3 bitangent = cross(normal, tangent);
	vec3 alongV = (secondEdge * uvFirst.x - firstEdge * uvSecond.x) / determinant;
	if (dot(bitangent, alongV) < 0)
		bitangent = -bitangent;
	vec3 local = sampleTexture(material.normalMap, coordinates, false).xyz * 2. - 1.;
	local.xy *= material.normalScale;
	if (dot(local, local) < 1e-12)
		return normal;
	return normalize(tangent * local.x + bitangent * local.y + normal * local.z);
}

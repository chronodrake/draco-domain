#version 460
#include "frame.glsl"
#include "surface.glsl"
layout(location = 0) flat in uint triangleIndex;
layout(location = 1) in vec3 cornerWeights;
layout(location = 0) out vec4 layer;
layout(rgba16f, set = 2, binding = 1) uniform readonly image2D background;

// 过滤被实体遮住的片元，用每层吸收光线的程度为颜色加权，显卡将所有可见层的贡献相加
void main()
{
	uint first = triangleIndex * 3;
	Material material = materials[uint(vertices[first].normal.w)];
	vec4 coordinates = vertices[first].coordinates * cornerWeights.x + vertices[first + 1].coordinates * cornerWeights.y + vertices[first + 2].coordinates * cornerWeights.z;
	float opacity = clamp(material.color.a * sampleTexture(material.colorMap, coordinates, false).a, 0, 1);
	if (opacity == 0) {
		layer = vec4(0);
		return;
	}

	vec3 direction = viewRay(gl_FragCoord.xy);
	Hit hit = surface(triangleIndex, cornerWeights, direction);
	float distance = length(hit.position - frame.eye.xyz);
	float opaqueDistance = imageLoad(background, ivec2(gl_FragCoord.xy)).a;
	if (opaqueDistance > 0 && distance >= opaqueDistance) {
		layer = vec4(0);
		return;
	}

	vec3 color = hit.emission + hit.baseColor * .14 * hit.ambientVisibility + sky(reflect(direction, hit.normal)) * .08;
	for (uint index = 0; index < frame.lightCount; ++index) {
		LightSample light = sampleLight(lights[index], hit.position);
		color += reflectedLight(hit, -direction, light.direction) * light.irradiance;
	}

	float absorption = -log(max(1. - opacity, .0001));
	layer = vec4(color * absorption, absorption);
}

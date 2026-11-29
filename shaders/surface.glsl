#include "material.glsl"
#include "environment.glsl"
#include "neural.glsl"
#include "light.glsl"
struct Hit {
	vec3 position, normal, baseColor;
	float metalness, roughness, ambientVisibility;
	vec3 emission;
};

// 使用三个顶点的插值权重还原交点，读取对应的材质并计算表面颜色和粗糙度
Hit surface(uint triangleIndex, vec3 cornerWeights, vec3 incomingDirection)
{
	Vertex firstVertex = worldVertex(triangleIndex * 3), secondVertex = worldVertex(triangleIndex * 3 + 1), thirdVertex = worldVertex(triangleIndex * 3 + 2);
	Hit hit;
	hit.position = firstVertex.position.xyz * cornerWeights.x + secondVertex.position.xyz * cornerWeights.y + thirdVertex.position.xyz * cornerWeights.z;
	hit.normal = normalize(firstVertex.normal.xyz * cornerWeights.x + secondVertex.normal.xyz * cornerWeights.y + thirdVertex.normal.xyz * cornerWeights.z);
	if (dot(hit.normal, incomingDirection) > 0)
		hit.normal = -hit.normal;
	Material material = materials[uint(firstVertex.normal.w)];
	vec4 coordinates = firstVertex.coordinates * cornerWeights.x + secondVertex.coordinates * cornerWeights.y + thirdVertex.coordinates * cornerWeights.z;
	vec4 colorSample = sampleTexture(material.colorMap, coordinates, true);
	vec4 surfaceSample = sampleTexture(material.surfaceMap, coordinates, false);
	hit.baseColor = material.color.rgb * colorSample.rgb;
	hit.ambientVisibility = mix(1., sampleTexture(material.occlusionMap, coordinates, false).r, material.occlusionStrength);
	hit.emission = material.emission.rgb * sampleTexture(material.emissionMap, coordinates, true).rgb;
	hit.normal = mappedNormal(material, coordinates, firstVertex, secondVertex, thirdVertex, hit.normal);
	hit.metalness = material.surface.x * surfaceSample.b;
	hit.roughness = clamp(material.surface.y * surfaceSample.g, .045, 1.);
	float blend = clamp(material.surface.z * frame.materialBlend, 0., 1.);
	if (blend > 0.) {
		vec4 tint = evaluateNetwork(sin(hit.position * vec3(6, 3, 4) + hit.normal * 2.), 0);
		hit.baseColor *= mix(vec3(1), .32 + 1.25 * tint.rgb, blend);
		hit.roughness = mix(hit.roughness, max(.05, tint.a * .5), blend);
	}
	return hit;
}

// 计算给定视线和入射光方向上的漫反射与镜面反射贡献，返回值已包含入射角的余弦
vec3 reflectedLight(Hit hit, vec3 view, vec3 lightDirection)
{
	vec3 halfDirection = normalize(view + lightDirection);
	float normalView = max(.001, dot(hit.normal, view)), normalLight = max(0., dot(hit.normal, lightDirection));
	float normalHalf = max(0., dot(hit.normal, halfDirection)), viewHalf = max(0., dot(view, halfDirection));
	vec3 normalReflectance = mix(vec3(.04), hit.baseColor, hit.metalness);
	vec3 fresnel = normalReflectance + (1. - normalReflectance) * pow(1. - viewHalf, 5.);
	float squaredAlpha = pow(hit.roughness, 4.), distributionTerm = normalHalf * normalHalf * (squaredAlpha - 1.) + 1.;
	float maskingFactor = pow(hit.roughness + 1., 2.) * .125;
	float specularFactor = squaredAlpha / (3.141593 * distributionTerm * distributionTerm * 4. * (normalView * (1. - maskingFactor) + maskingFactor) * (normalLight * (1. - maskingFactor) + maskingFactor));
	return ((1. - fresnel) * (1. - hit.metalness) * hit.baseColor / 3.141593 + fresnel * specularFactor) * normalLight;
}

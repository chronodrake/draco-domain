struct Light {
	vec4 position, power;
	vec4 directionAndType, rangeAndCone;
};
layout(set = 1, binding = 3, std430) readonly buffer Lights
{
	Light lights[];
};
struct LightSample {
	vec3 direction, irradiance;
	float distance;
};

// 计算从表面指向光源的方向与到达表面的辐照度，点光源按距离平方衰减
LightSample sampleLight(Light light, vec3 position)
{
	LightSample result;
	if (light.directionAndType.w == 1.) {
		result.direction = -light.directionAndType.xyz;
		result.distance = frame.sceneRadius * 20.;
		result.irradiance = light.power.rgb;
		return result;
	}
	vec3 delta = light.position.xyz - position;
	result.distance = max(length(delta), .001);
	result.direction = delta / result.distance;
	float strength = 1. / (result.distance * result.distance);
	if (light.rangeAndCone.x > 0.) {
		float cutoff = clamp(1. - pow(result.distance / light.rangeAndCone.x, 4.), 0., 1.);
		strength *= cutoff * cutoff;
	}
	if (light.directionAndType.w == 2.) {
		float angle = dot(-result.direction, light.directionAndType.xyz);
		strength *= clamp((angle - light.rangeAndCone.z) / max(.00001, light.rangeAndCone.y - light.rangeAndCone.z), 0., 1.);
	}
	result.irradiance = light.power.rgb * strength;
	return result;
}

#include "frame.glsl"
#include "surface.glsl"
#include "lightClusters.glsl"
layout(set = 2, binding = 6, std430) readonly buffer TileLights
{
	uint lightMasks[];
};
layout(local_size_x = 8, local_size_y = 8) in;
layout(r32ui, set = 2, binding = 0) uniform readonly uimage2D ids;
layout(rgba16f, set = 2, binding = 1) uniform writeonly image2D radiance;
#ifdef HYBRID
layout(set = 1, binding = 4) uniform accelerationStructureEXT world;

// 沿指定方向在限定距离内查找最近的三角形，命中时返回三角形编号及交点在三个顶点上的权重
bool trace(vec3 origin, vec3 direction, float distance, out uint triangleIndex, out vec3 cornerWeights)
{
	rayQueryEXT intersectionTest;
	rayQueryInitializeEXT(intersectionTest, world, gl_RayFlagsNoneEXT, 255, origin, frame.sceneRadius * .00005, direction, distance);
	while (rayQueryProceedEXT(intersectionTest)) {
		uint triangle = rayQueryGetIntersectionInstanceCustomIndexEXT(intersectionTest, false) + rayQueryGetIntersectionPrimitiveIndexEXT(intersectionTest, false);
		vec2 weights = rayQueryGetIntersectionBarycentricsEXT(intersectionTest, false);
		if (coversIntersection(triangle, weights))
			rayQueryConfirmIntersectionEXT(intersectionTest);
	}
	if (rayQueryGetIntersectionTypeEXT(intersectionTest, true) == gl_RayQueryCommittedIntersectionNoneEXT)
		return false;
	triangleIndex = rayQueryGetIntersectionInstanceCustomIndexEXT(intersectionTest, true) + rayQueryGetIntersectionPrimitiveIndexEXT(intersectionTest, true);
	vec2 coordinates = rayQueryGetIntersectionBarycentricsEXT(intersectionTest, true);
	cornerWeights = vec3(1 - coordinates.x - coordinates.y, coordinates);
	return true;
}
#else
layout(set = 2, binding = 3) uniform sampler2D shadow;

// 将世界位置投影到灯光深度图，比较周围九个深度样本并返回可见光源的比例
float shadowMap(vec3 worldPosition)
{
	vec4 clip = frame.lightProjection * vec4(worldPosition, 1);
	vec3 coordinates = clip.xyz / clip.w;
	coordinates.xy = coordinates.xy * .5 + .5;
	if (any(lessThan(coordinates, vec3(0))) || any(greaterThan(coordinates, vec3(1))))
		return 1.;
	vec2 texel = 1. / textureSize(shadow, 0);
	float lightVisibility = 0.;
	for (int y = -1; y <= 1; ++y)
		for (int x = -1; x <= 1; ++x)
			lightVisibility += float(coordinates.z - .001 < texture(shadow, coordinates.xy + vec2(x, y) * texel).r);
	return lightVisibility / 9.;
}
#endif

// 求一盏灯对当前像素的直接光照贡献，被遮挡或超出作用范围时返回零
vec3 shadeLight(uint index, Hit hit, vec3 direction, vec3 origin)
{
	LightSample light = sampleLight(lights[index], hit.position);
	if (dot(light.direction, hit.normal) <= 0 || !any(greaterThan(light.irradiance, vec3(0))))
		return vec3(0);
	float visibility = 1.;
#ifdef HYBRID
	uint triangle;
	vec3 weights;
	if (trace(origin, light.direction, light.distance, triangle, weights))
		visibility = 0.;
#else
	if (index == 0)
		visibility = shadowMap(origin);
#endif
	return visibility * reflectedLight(hit, -direction, light.direction) * light.irradiance;
}

// 少量灯逐一求值，灯数较多时只遍历该像素所属空间小块中标记的光源
vec3 directLighting(ivec2 pixel, Hit hit, vec3 direction, vec3 origin)
{
	vec3 result = vec3(0);
	if (frame.lightCount <= 8) {
		for (uint index = 0; index < frame.lightCount; ++index)
			result += shadeLight(index, hit, direction, origin);
		return result;
	}
	float distance = (frame.viewProjection * vec4(hit.position, 1)).w;
	uint start = lightMaskStart(uvec2(pixel) / lightTileSize, lightSlice(distance));
	for (uint word = 0; word < (frame.lightCount + 31) / 32; ++word) {
		uint bits = lightMasks[start + word];
		while (bits != 0) {
			uint bit = findLSB(bits);
			result += shadeLight(word * 32 + bit, hit, direction, origin);
			bits &= bits - 1;
		}
	}
	return result;
}

#ifdef HYBRID
// 水面等光滑表面的反射射线命中物体后，从交点重新计算照明，使镜中物体保留灯光、阴影与自发光
vec3 reflectedRadiance(Hit reflectedHit, vec3 reflectedDirection)
{
	vec3 origin = reflectedHit.position + reflectedHit.normal * frame.sceneRadius * .00025;
	vec3 radiance = reflectedHit.emission + reflectedHit.baseColor * .14 * reflectedHit.ambientVisibility;
	for (uint index = 0; index < frame.lightCount; ++index)
		radiance += shadeLight(index, reflectedHit, reflectedDirection, origin);
	return radiance;
}
#endif

// 根据可见三角形编号还原当前像素的表面属性，计算光照并保存颜色和相机距离
void main()
{
	ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(pixel, ivec2(uvec2(frame.width, frame.height)))))
		return;
	vec3 direction = viewRay(vec2(pixel) + .5);
	uint visibleNumber = imageLoad(ids, pixel).x;
	if (visibleNumber == 0) {
		imageStore(radiance, pixel, vec4(sky(direction), 0));
		return;
	}
	uint triangleIndex = visibleNumber - 1;
	vec3 firstCorner = worldVertex(triangleIndex * 3).position.xyz, firstEdge = worldVertex(triangleIndex * 3 + 1).position.xyz - firstCorner, secondEdge = worldVertex(triangleIndex * 3 + 2).position.xyz - firstCorner;
	vec3 perpendicular = cross(direction, secondEdge), fromCorner = frame.eye.xyz - firstCorner, crossOffset = cross(fromCorner, firstEdge);
	float determinant = dot(firstEdge, perpendicular);
	vec2 coordinates = vec2(dot(fromCorner, perpendicular), dot(direction, crossOffset)) / determinant;
	Hit hit = surface(triangleIndex, vec3(1. - coordinates.x - coordinates.y, coordinates), direction);
	vec3 origin = hit.position + hit.normal * frame.sceneRadius * .00025;
	float ambientVisibility = 1.;
	vec3 reflection = sky(reflect(direction, hit.normal));
#ifdef HYBRID
	uint otherTriangle;
	vec3 cornerWeights, reflectedDirection = reflect(direction, hit.normal);
	if (trace(origin, reflectedDirection, frame.sceneRadius * 8., otherTriangle, cornerWeights)) {
		Hit reflectedHit = surface(otherTriangle, cornerWeights, reflectedDirection);
		reflection = reflectedHit.baseColor * .55 + reflectedHit.emission;
		if (hit.roughness < .25)
			reflection = reflectedRadiance(reflectedHit, reflectedDirection);
	}
	ambientVisibility = trace(origin, normalize(hit.normal + vec3(.24, .13, .19)), frame.sceneRadius * .3, otherTriangle, cornerWeights) ? .58 : 1.;
#else
	for (int index = 0; index < 4; ++index) {
		const ivec2 offsets[4] = ivec2[](ivec2(4, 0), ivec2(-4, 0), ivec2(0, 4), ivec2(0, -4));
		ivec2 delta = offsets[index];
		uint neighbor = imageLoad(ids, clamp(pixel + delta, ivec2(0), ivec2(uvec2(frame.width, frame.height)) - 1)).x;
		if (neighbor == 0 || neighbor == visibleNumber)
			continue;
		vec3 center = (worldVertex((neighbor - 1) * 3).position.xyz + worldVertex((neighbor - 1) * 3 + 1).position.xyz + worldVertex((neighbor - 1) * 3 + 2).position.xyz) / 3.;
		vec3 toNeighbor = center - hit.position;
		float distanceToNeighbor = length(toNeighbor);
		ambientVisibility -= .16 * smoothstep(.02, .3, dot(hit.normal, toNeighbor / max(distanceToNeighbor, 1e-6))) * (1. - smoothstep(0., frame.sceneRadius * .1, distanceToNeighbor));
	}
#endif
	// 视线接近平滑表面的切线方向时反射增强，粗糙表面的高光在更大的方向范围内分散
	vec3 reflectance = mix(vec3(.04), hit.baseColor, hit.metalness);
	float grazing = pow(1. - clamp(dot(hit.normal, -direction), 0., 1.), 5.);
	reflectance += (1. - reflectance) * grazing * (1. - hit.roughness);
	vec3 color = (hit.baseColor * .14 + reflection * reflectance) * ambientVisibility * hit.ambientVisibility + hit.emission;
	color += directLighting(pixel, hit, direction, origin);
	if (frame.debugView == 1)
		color = hit.normal * .5 + .5;
	if (frame.debugView == 2)
		color = fract(vec3(.618, .347, .713) * float(visibleNumber));
	imageStore(radiance, pixel, vec4(color, length(hit.position - frame.eye.xyz)));
}

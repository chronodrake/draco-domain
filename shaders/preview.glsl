layout(local_size_x = 8, local_size_y = 8) in;
#ifdef IDENTIFIERS
layout(set = 2, binding = 0) uniform usampler2D source;
#else
layout(set = 2, binding = 0) uniform sampler2D source;
#endif
layout(rgba8, set = 2, binding = 1) uniform writeonly image2D preview;

// 将源图像缩小到预览尺寸，给三角形编号分配颜色并将深度或场景亮度转换到显示范围
void main()
{
	ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
	ivec2 size = imageSize(preview);
	if (any(greaterThanEqual(pixel, size)))
		return;
	vec2 coordinate = (vec2(pixel) + .5) / vec2(size);
#ifdef IDENTIFIERS
	uint number = textureLod(source, coordinate, 0).r;
	vec3 color = fract(float(number) * vec3(.618, .347, .713));
#else
	vec3 color = textureLod(source, coordinate, 0).rgb;
#ifdef DEPTH
	color = vec3(1. - pow(clamp(color.r, 0., 1.), 128.));
#endif
#ifdef RADIANCE
	color = pow(max(color, vec3(0)) / (1. + max(color, vec3(0))), vec3(1. / 2.2));
#endif
#endif
	imageStore(preview, pixel, vec4(color, 1));
}

#include "frame.glsl"
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba16f, set = 2, binding = 1) uniform readonly image2D source;
layout(rgba8, set = 2, binding = 2) uniform writeonly image2D target;
#ifdef STORE_HISTORY
layout(rgba16f, set = 2, binding = 3) uniform writeonly image2D history;
#endif

// 将场景中的线性亮度压缩并编码为屏幕颜色，需要跨帧累积时保存线性颜色和表面距离
void main()
{
	ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(pixel, ivec2(uvec2(frame.width, frame.height)))))
		return;
	vec4 sampleValue = imageLoad(source, pixel);
#ifdef STORE_HISTORY
	imageStore(history, pixel, sampleValue);
#endif
	vec3 color = sampleValue.rgb;
	color = max(color * frame.exposure, vec3(0));
	color = clamp((color * (2.51 * color + .03)) / (color * (2.43 * color + .59) + .14), 0., 1.);
	color = mix(1.055 * pow(color, vec3(1. / 2.4)) - .055, 12.92 * color, lessThanEqual(color, vec3(.0031308)));
	imageStore(target, pixel, vec4(color, 1));
}

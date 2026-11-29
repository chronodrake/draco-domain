struct TextureRef {
	uint start, width, height, coordinateSet;
	uint wrapU, wrapV, nearest, reserved;
};
layout(set = 1, binding = 5, std430) readonly buffer TexturePixels
{
	uint texels[];
};

// 根据材质指定的边缘模式，将超出图像范围的坐标映射到有效像素
int wrapCoordinate(int coordinate, int extent, uint mode)
{
	if (mode == 1)
		return clamp(coordinate, 0, extent - 1);
	int period = mode == 2 ? extent * 2 : extent;
	int position = ((coordinate % period) + period) % period;
	if (mode == 2 && position >= extent)
		return period - 1 - position;
	return position;
}

// 解包一个四通道像素，颜色纹理在插值之前转换成线性亮度
vec4 readTexel(TextureRef textureRef, ivec2 point, bool color)
{
	int column = wrapCoordinate(point.x, int(textureRef.width), textureRef.wrapU);
	int row = wrapCoordinate(point.y, int(textureRef.height), textureRef.wrapV);
	vec4 value = unpackUnorm4x8(texels[textureRef.start + uint(row) * textureRef.width + uint(column)]);
	if (color) {
		value.rgb = mix(pow((value.rgb + .055) / 1.055, vec3(2.4)), value.rgb / 12.92, lessThanEqual(value.rgb, vec3(.04045)));
	}
	return value;
}

// 按材质选择纹理坐标组，使用最近像素或四个相邻像素的加权平均
vec4 sampleTexture(TextureRef textureRef, vec4 coordinates, bool color)
{
	if (textureRef.width == 0)
		return vec4(1);
	vec2 uv = textureRef.coordinateSet == 0 ? coordinates.xy : coordinates.zw;
	vec2 position = uv * vec2(textureRef.width, textureRef.height);
	if (textureRef.nearest != 0)
		return readTexel(textureRef, ivec2(floor(position)), color);
	position -= .5;
	ivec2 corner = ivec2(floor(position));
	vec2 weight = fract(position);
	vec4 top = mix(readTexel(textureRef, corner, color), readTexel(textureRef, corner + ivec2(1, 0), color), weight.x);
	vec4 bottom = mix(readTexel(textureRef, corner + ivec2(0, 1), color), readTexel(textureRef, corner + ivec2(1, 1), color), weight.x);
	return mix(top, bottom, weight.y);
}

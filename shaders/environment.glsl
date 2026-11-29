// 将世界空间的射线方向换成全景图的经度和纬度，背景与表面反射由此看到同一片天空
vec3 sky(vec3 direction)
{
	if (frame.environment.y == 0)
		return mix(vec3(.14, .19, .23), vec3(.028, .065, .13), clamp(direction.y * .65 + .45, 0, 1));

	const float pi = 3.14159265;
	float longitude = atan(direction.x, -direction.z);
	float latitude = asin(clamp(direction.y, -1., 1.));
	vec2 coordinates = vec2(.5 + longitude / (2. * pi), .5 - latitude / pi);
	TextureRef panorama = TextureRef(frame.environment.x, frame.environment.y, frame.environment.z, 0, 0, 1, 0, 0);
	return sampleTexture(panorama, vec4(coordinates, 0, 0), true).rgb;
}

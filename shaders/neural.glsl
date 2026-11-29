layout(std430, set = 3, binding = 0) readonly buffer Network
{
	float weights[];
};

// 在按深度、行和列存放的三维规则网格中，读取一个格点上的四个输出分量
vec4 readGridPoint(ivec3 point, int start)
{
	int address = start + 4 * (point.x + 32 * (point.y + 32 * point.z));
	return vec4(weights[address], weights[address + 1], weights[address + 2], weights[address + 3]);
}

// 将输入映射到查找表的格子，在周围八个格点之间进行三线性插值
vec4 sampleGrid(vec3 features, int offset)
{
	float extent = offset == 0 ? 1. : 2.;
	int start = 136;
	if (offset != 0)
		start += 32 * 32 * 32 * 4;
	vec3 coordinate = clamp(features / extent * .5 + .5, 0., 1.) * 31.;
	ivec3 low = ivec3(floor(coordinate)), high = min(low + 1, ivec3(31));
	vec3 fraction = fract(coordinate);
	vec4 result = vec4(0);
	for (int z = 0; z < 2; ++z)
		for (int y = 0; y < 2; ++y)
			for (int x = 0; x < 2; ++x) {
				ivec3 corner = ivec3(x == 0 ? low.x : high.x, y == 0 ? low.y : high.y, z == 0 ? low.z : high.z);
				vec3 weight = mix(1. - fraction, fraction, bvec3(x != 0, y != 0, z != 0));
				result += readGridPoint(corner, start) * weight.x * weight.y * weight.z;
			}
	return result;
}

// 用三个输入特征计算八个隐藏单元，再输出四个介于零和一之间的值，offset 指向当前网络的第一项权重
vec4 evaluateNetwork(vec3 features, int offset)
{
	if (weights.length() > 136)
		return sampleGrid(features, offset);
	float hiddenValues[8];
	for (int hiddenIndex = 0; hiddenIndex < 8; ++hiddenIndex) {
		int weightStart = offset + hiddenIndex * 4;
		hiddenValues[hiddenIndex] = max(0., dot(features, vec3(weights[weightStart], weights[weightStart + 1], weights[weightStart + 2])) + weights[weightStart + 3]);
	}
	vec4 result;
	for (int outputIndex = 0; outputIndex < 4; ++outputIndex) {
		int weightStart = offset + 32 + outputIndex * 9;
		float weightedSum = weights[weightStart + 8];
		for (int hiddenIndex = 0; hiddenIndex < 8; ++hiddenIndex)
			weightedSum += hiddenValues[hiddenIndex] * weights[weightStart + hiddenIndex];
		result[outputIndex] = 1. / (1. + exp(-clamp(weightedSum, -32., 32.)));
	}
	return result;
}

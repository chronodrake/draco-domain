// 每个线程计算一个查找表格点，前 136 个浮点数保存两个网络的权重，后续空间保存输出
extern "C" __global__ void bakeNetwork(float *values, unsigned total)
{
	unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
	if (index >= total)
		return;

	constexpr unsigned side = 32;
	constexpr unsigned cells = side * side * side;
	unsigned model = index / cells;
	unsigned cell = index % cells;
	float extent = model == 0 ? 1.f : 2.f;
	float features[3];
	for (unsigned axis = 0; axis < 3; ++axis) {
		features[axis] = (2.f * float(cell % side) / float(side - 1) - 1.f) * extent;
		cell /= side;
	}

	const float *weights = values + model * 68;
	float hidden[8];
	for (unsigned unit = 0; unit < 8; ++unit) {
		unsigned start = unit * 4;
		float sum = weights[start + 3];
		for (unsigned axis = 0; axis < 3; ++axis)
			sum += features[axis] * weights[start + axis];
		hidden[unit] = fmaxf(0.f, sum);
	}
	for (unsigned channel = 0; channel < 4; ++channel) {
		unsigned start = 32 + channel * 9;
		float sum = weights[start + 8];
		for (unsigned unit = 0; unit < 8; ++unit)
			sum += hidden[unit] * weights[start + unit];
		values[136 + index * 4 + channel] = 1.f / (1.f + expf(-fminf(32.f, fmaxf(-32.f, sum))));
	}
}

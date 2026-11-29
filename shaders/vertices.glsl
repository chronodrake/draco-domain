struct Vertex {
	vec4 position, normal, coordinates;
};
layout(std430, set = 1, binding = 0) readonly buffer Vertices
{
	Vertex vertices[];
};

layout(std430, set = 1, binding = 6) readonly buffer InstanceTransforms
{
	mat4 instanceTransforms[];
};

// 读取顶点所属物体的刚体变换，静止物体可直接使用导入时的世界坐标
Vertex worldVertex(uint index)
{
	Vertex vertex = vertices[index];
	float tag = vertex.position.w;
	vertex.position.w = 1;
	if (tag >= 2) {
		mat4 transform = instanceTransforms[uint(tag) - 2u];
		vertex.position = transform * vertex.position;
		vertex.normal.xyz = mat3(transform) * vertex.normal.xyz;
	}
	return vertex;
}

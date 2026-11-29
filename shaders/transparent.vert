#version 460
#include "frame.glsl"
#include "vertices.glsl"
layout(location = 0) flat out uint triangleIndex;
layout(location = 1) out vec3 cornerWeights;

// 投影透明表面的顶点，并向像素着色器传递三角形编号和用于插值的三个顶点权重
void main()
{
	uint index = uint(gl_VertexIndex);
	triangleIndex = index / 3u;
	cornerWeights = vec3(0);
	cornerWeights[index % 3u] = 1;
	gl_Position = frame.viewProjection * worldVertex(index).position;
}

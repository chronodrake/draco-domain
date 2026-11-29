#version 460
#include "frame.glsl"
#include "vertices.glsl"
layout(location = 0) flat out uint triangleNumber;

// 将世界坐标转换为屏幕绘制所需的坐标，并将三角形编号传给片元阶段
void main()
{
	gl_Position = frame.viewProjection * worldVertex(gl_VertexIndex).position;
	triangleNumber = uint(gl_VertexIndex) / 3 + 1;
}

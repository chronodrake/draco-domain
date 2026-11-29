#version 460
#include "frame.glsl"
#include "vertices.glsl"

// 从光源方向投影三角形，以便深度图记录每条光线上最近的表面
void main()
{
	gl_Position = frame.lightProjection * worldVertex(gl_VertexIndex).position;
}

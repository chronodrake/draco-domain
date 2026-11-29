#include "frame.glsl"
#include "vertices.glsl"
layout(location = 0) flat out uint triangleNumber;
layout(location = 1) flat out uint materialIndex;
layout(location = 2) out vec4 coordinates;

// 把顶点投影到相机或光源视图，并传递用于逐像素判断镂空区域的纹理坐标
void main()
{
	Vertex vertex = worldVertex(gl_VertexIndex);
	triangleNumber = uint(gl_VertexIndex) / 3 + 1;
	materialIndex = uint(vertex.normal.w);
	coordinates = vertex.coordinates;
#ifdef SHADOW
	gl_Position = frame.lightProjection * vertex.position;
#else
	gl_Position = frame.viewProjection * vertex.position;
#endif
}

#version 460
layout(location = 0) flat in uint triangleNumber;
layout(location = 0) out uint visible;

// 将通过深度测试的三角形编号写入当前像素，编号零留给背景
void main()
{
	visible = triangleNumber;
}

const uint lightTileSize = 32;
const uint lightDepthSlices = 8;

// 将观察深度按对数划分为八段，使靠近相机的小物体也能使用较细的光源列表
uint lightSlice(float distance)
{
	float nearDistance = frame.sceneRadius * .002;
	float normalized = log(max(distance, nearDistance) / nearDistance) / log(6000.);
	return uint(clamp(floor(normalized * lightDepthSlices), 0., float(lightDepthSlices - 1)));
}

// 定位屏幕小块和深度层共同对应的光源集合，每个三十二位整数记录三十二盏灯
uint lightMaskStart(uvec2 tile, uint slice)
{
	uint columns = (frame.width + lightTileSize - 1) / lightTileSize;
	uint rows = (frame.height + lightTileSize - 1) / lightTileSize;
	uint words = (frame.lightCount + 31) / 32;
	return ((slice * rows + tile.y) * columns + tile.x) * words;
}

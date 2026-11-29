# 月夜龙巢素材说明

场景入口为同目录的 `eyrie.gltf`。它引用 `eyrie.bin` 中的三角形、纹理坐标和法线，以及同目录的图片。整个目录可以一起复制，查看器从场景文件所在位置解析这些相对路径。

## 龙模型与摄影素材

- **Tarisland – Dragon (High Poly)**。Doctor A. 发布于 Sketchfab，使用 CC BY 4.0 许可。此场景从原模型的 `Qishilong_attack01` 动作中取出抬爪姿态，调整比例与朝向，将原作颜色和法线贴图转换为 PNG，并为工程的金属度与粗糙度着色方式设置表面参数。[作品](https://sketchfab.com/3d-models/tarisland-dragon-high-poly-ecf63885166c40e2bbbcdf11cd14e65f) · [模型来源与许可](https://github.com/BabylonJS/Assets/tree/master/meshes/tarisland_dragon) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **峭壁与远山**。洞壁采用 Poly Haven 的岩面照片与法线贴图。天空合成使用 Alps Field 的山脊、Qwantani Night 的星野和 Kloofendal 的云层，并重新调整色调与高度。Poly Haven 将这些资源以 CC0 发布。[岩面](https://polyhaven.com/a/rock_face_03) · [远山](https://polyhaven.com/a/alps_field) · [夜空](https://polyhaven.com/a/qwantani_night) · [薄云](https://polyhaven.com/a/kloofendal_48d_partly_cloudy_puresky)
- **银河**。ESO / S. Brunier 摄制的全天银河全景，作品编号 eso0932a。场景旋转了天球方向，并降低亮度，使尘带融入月光。[原图与署名](https://www.eso.org/public/images/eso0932a/) · [ESO 素材使用条款](https://www.eso.org/public/outreach/copyright/)
- **月面**。NASA 科学可视化工作室发布的 CGI Moon Kit，月表颜色依据 Lunar Reconnaissance Orbiter Camera 观测制成。场景将颜色图投影到球面并重新计算光照。[NASA CGI Moon Kit](https://svs.gsfc.nasa.gov/4720/)

## 重新制作

已生成的场景可以直接运行。需要修改造型时，在工程根目录使用 Python、NumPy、SciPy、Pillow 和 OpenCV 运行下方命令。首次制作会下载原始素材到 `build/eyrie-sources`，再次制作会复用缓存。

```powershell
python tools/lair/build_eyrie.py
```

`build_eyrie.py` 布置岩台、水面、巢枝、龙卵、蕨叶、矿床和灯位。`guardian.py` 从原作骨骼动作得到护巢姿态。`textures.py` 生成完整的月夜全景、卵壳裂纹和矿物色带。`geometry.py` 将这些数据写成 glTF。

开场镜头使用 glTF 透视相机，节点附加字段 `orbitDistance` 表示环绕中心沿镜头方向离相机有多远。场景附加字段 `environmentTexture` 指向经纬度全景纹理，`bloom` 控制明亮区域周围的柔光。三种渲染模式共用这份场景描述。

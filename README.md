# 龙域神经渲染器

这是一个面向 Windows 的 C++20 / Vulkan 1.3 渲染实验工程。同一个场景可以在窗口里交互观察，也可以用固定参数渲染成 PNG。两种入口共用场景加载、着色程序和帧图

![使用默认场景生成的路径追踪图像](docs/studio.png)

示例图使用逐像素神经材质与神经体积，分辨率为 960 × 540，每帧每像素发射 4 条相机射线，累计 64 帧。

## 月夜龙巢课程展示

双击 [月夜龙巢.cmd](月夜龙巢.cmd) 即可从洞口观看护巢的西方龙。演示以 1600 × 900 打开窗口，优先使用混合光追。场景、贴图和天空均随工程提供，展示时可以离线运行。

![渲染器实际输出的月夜龙巢](docs/moonlit-eyrie.png)

| 操作 | 画面变化 |
| --- | --- |
| 按住鼠标左键拖动，转动滚轮 | 围绕龙巢改变观察角度，靠近查看鳞甲、翼膜和龙卵 |
| 按 Home | 回到开场构图 |
| 按 F1 | 显示或收起控制面板 |
| 按 1、2、3 | 切换光栅、混合光追、路径追踪，路径追踪在镜头停稳后逐帧细化间接照明 |

五盏灯分工照亮巢穴。方向光模拟远处的月光，为双翼勾出冷色边缘。两盏点光源分别照亮暖色卵巢与蓝绿色矿床。两盏聚光灯从洞口和翼后照入，限定面部与背鳞的受光区域。夜空全景随观察方向采样，水面也能映出同一轮月亮。

龙采用 Tarisland 有翼模型的一帧抬爪姿态。制作工具先计算骨骼对顶点的影响，再写出查看器可以直接加载的静态网格。鼠标移动时，相机、遮挡、阴影与反射都会重新计算。制作过程与素材署名见 [场景资源说明](assets/scenes/moonlit-eyrie/CREDITS.md)。

以下命令使用相同的开场相机导出课程展示图片。

```powershell
.\build\vs\Release\dragon.exe --headless --scene assets/scenes/moonlit-eyrie/eyrie.gltf --mode hybrid --width 1920 --height 1080 --frames 64 --output build/moonlit-eyrie.png
```

## 在本机启动

双击 `build/vs/Release/dragon.exe` 打开查看器。程序从可执行文件旁边的 `assets` 和 `programs` 目录加载资源。在 PowerShell 中也可以直接运行以下命令。

```powershell
Set-Location 'F:\龙域\neural-renderer'
.\build\vs\Release\dragon.exe
```

| 操作 | 效果 |
| --- | --- |
| 在场景中按住鼠标左键拖动，转动滚轮 | 环绕场景中心旋转相机，拉近或拉远 |
| 按 `1`、`2`、`3` | 依次选择光栅、混合光追、路径追踪 |
| 按 `N` | 在光栅和混合模式下切换着色结果、表面朝向和三角形编号 |
| 展开 Parameters | 调整曝光、神经材质混合比例、体积密度及跨帧累积 |
| 展开 Scene、Frame graph 或 GPU timings | 浏览物体、查看本帧要执行的步骤及各步骤的显卡耗时 |
| 展开 Resources 并选择 Preview | 查看选中图像，深度显示为灰度，三角形编号显示为不同颜色，预览最长边为 512 像素 |
| 将场景文件拖入窗口 | 加载新场景，文件读取失败时面板显示原因并保留原场景 |
| 按住 Shift 拖入模型权重 JSON，或按 `F5` | 更换神经模型，或重新读取当前选择的场景和模型 |
| 按 `Esc` | 关闭查看器 |

## 渲染一张图

以下命令可以直接在工程目录运行。它们生成一张图像、一份逐帧性能报告和一份 Graphviz 可以打开的步骤依赖图。截图保存最后一帧的场景画面。

```powershell
.\build\vs\Release\dragon.exe --headless --mode hybrid --validate --width 1280 --height 720 --frames 32 --seed 41 --density 0.6 --output build/studio-hybrid.png --report build/studio-hybrid.json --graph build/studio-hybrid.dot
```

| 模式 | 画面的生成方式 |
| --- | --- |
| `raster` | 显卡先找出可见的网格分块，每个像素保存最近的三角形编号，再从三角形恢复材质并计算光照。第一盏灯使用阴影深度图 |
| `hybrid` | 主视图仍由光栅绘制，材质着色时发射射线计算阴影、反射和局部遮蔽 |
| `path` | 为每个像素发射相机射线，在命中的表面计算直接光照，并继续采样反射方向，最多追踪三次表面反弹。用 `--samples` 调整每帧的相机射线数 |

`--single-queue` 使用单队列路径。`--workers` 支持 1 到 32 个命令录制线程，默认 12 个。`--full-detail` 保留完整几何，便于单独测量远距离简化带来的变化。`--help` 可查看全部启动选项。

## 场景、材质与运动

`--scene` 接受工程自带的场景 JSON、glTF、GLB 或预处理包 `.drscene`。glTF 加载器遍历默认场景的节点树，组合父子变换，读取三角形网格、基础颜色、金属度与粗糙度、法线、环境遮蔽和自发光纹理，以及点光源、方向光和聚光灯。支持两套纹理坐标。纹理解码为八位 RGBA 像素。

glTF 的 `MASK` 材质按透明度阈值开孔，光栅可见性、阴影图和射线交点使用相同判定。`BLEND` 材质在体积之后绘制，通过累积每层吸收的光量近似多层透明混合。目前半透明物体主要影响相机看到的画面，二次射线不计算玻璃折射或透射阴影。

工程 JSON 可参考 `assets/scenes/studio.json`。球体使用半径，长方体的 `extent` 存放三个方向的半边长。材质的 `neural` 控制它参与神经着色的程度，`opacity` 控制透明度。可以在物体中添加如下字段，使它每秒往返一次，在初始位置两侧平移并绕竖直轴旋转。

```json
"motion": {
  "travel": [0.75, 0, 0],
  "frequency": 1,
  "swingDegrees": 25
}
```

运动按每帧 1/60 秒的模拟时间求值。每个网格的三角形空间索引保留，运动只更新场景级实例索引和着色器读取的变换。光栅与混合模式在相机移动时为静态场景重投影历史颜色；含运动物体的场景逐帧重新采样。glTF 节点按导入时的姿态加载，骨骼蒙皮、形变及 glTF 动画轨道尚未接入。

离线打包会预先解码纹理、生成网格分块和远距离简化网格。加载时逐段校验 SHA-256（根据文件内容计算的摘要），数据相同时再次执行打包会保留原文件。

```powershell
.\build\vs\Release\dragonCook.exe assets/scenes/studio.json assets/models/demo.json build/studio.drscene
.\build\vs\Release\dragon.exe --scene build/studio.drscene
```

## 神经材质与体积

示例附带两个训练好的小型网络。每个网络接收三个数，经过八个隐藏单元，输出四个数。材质网络根据位置和法线构造的特征修正表面颜色与粗糙度。体积网络给出介质颜色与密度，着色器沿视线采样并累积透射率。默认场景的体积密度为零，可使用 `--density 0.8` 打开。

| `--inference` 取值 | 计算发生的位置和时间 |
| --- | --- |
| `shader` | 绘制期间由 Vulkan 着色器对当前表面或体积采样点直接执行网络 |
| `baked` | 加载模型时在中央处理器上为每个网络计算 32 × 32 × 32 个格点，绘制时在相邻八个格点之间插值 |
| `onnx-cpu`、`directml` | 在模型准备阶段使用 ONNX Runtime 批量计算同样的格点，分别使用中央处理器或 DirectML |
| `cuda` | 在模型准备阶段使用 CUDA 内核填充表格，优先与 Vulkan 共享显存，用时间线信号量协调访问 |
| `cuda-staging` | 使用相同 CUDA 内核，将结果通过主机可见的暂存缓冲复制给 Vulkan |

程序在实验报告的 `inference` 中记录实际采用的后端。外部推理无法完成时，会尝试可用的暂存或中央处理器路径。演示网络使用 32 位浮点数。训练工具独立运行，渲染器只读取权重和导出后的模型。执行下面两步需要分别安装 PyTorch 和 onnx。

```powershell
python tools/trainModel.py build/trained.json --steps 1200 --seed 41
python tools/exportOnnx.py build/trained.json
.\build\vs\Release\dragon.exe --model build/trained.json --inference directml
```

## 构建与测试

本机已经配置好的目录是 `build/vs`，其中启用了 CUDA、ONNX 和显卡图像测试。重新编译和验证可以使用以下命令。

```powershell
cmake --build build/vs --config Release --parallel 12
ctest --test-dir build/vs -C Release --output-on-failure
```

新机器需要 Visual Studio 2022 的 C++ 桌面工具链、CMake 3.25 或以上、Python 3.10 或以上和 Vulkan SDK。SDK 需要包含 glslc、glm、Vulkan Memory Allocator 头文件以及 SPIRV-Reflect 源文件。将 `VCPKG_ROOT` 指向 vcpkg 根目录，预设会使用项目清单安装 SDL3、Dear ImGui、meshoptimizer、tinygltf、stb 和 nlohmann-json。图像测试还需要 Python 的 Pillow 与 NumPy。

```powershell
cmake --preset windows -DDRAGON_GPU_TESTS=ON
cmake --build --preset release --parallel 12
ctest --preset release
```

这个预设输出到 `build/windows/Release`。核心渲染和着色器推理只依赖 Vulkan。配置 ONNX 后端时设置 `DRAGON_ONNX_INCLUDE` 和 `DRAGON_ONNX_BIN`，分别指向运行时 C 接口头文件与 DLL 目录。DirectML 需要包含该执行提供程序的 ONNX Runtime 发行版。配置 CUDA 后端时设置 `DRAGON_CUDA_INCLUDE`、`DRAGON_CUDA_LIBRARY` 和 `DRAGON_NVRTC`，分别指向 CUDA 头文件目录、驱动导入库及 NVRTC 编译器 DLL。

## 批量实验与报告

```powershell
python tools/experiment.py experiments/studio.json --executable build/vs/Release/dragon.exe --output build/studio-sweep
python tools/makeBenchmark.py build/medium.json --profile medium
.\build\vs\Release\dragon.exe --headless --scene build/medium.json --width 2560 --height 1440 --full-detail --frames 180 --output build/medium.png --report build/medium-profile.json
```

参数扫描为每种组合创建独立目录，并记录场景、模型、程序与输出图像的哈希。实验描述可通过 `reference` 指定同尺寸参考图，工具将计算平均像素误差、峰值信噪比及按小窗口计算的结构相似性。扫描输出目录需要使用新名称，以免混入上次的图像。

逐帧报告中，`wallMs` 从调用设备执行一帧开始计时，到本帧绘制结束、耗时可读为止。`passesMs` 由显卡时间戳得到，异步执行时有些步骤可能重叠。`workerRecordMs` 和 `workerMergeMs` 分别是等待并行录制完成与合并命令段的时间。光栅报告的 `drawnOpaqueTriangles` 是截图帧经过剔除后提交的不透明三角形数，包括最终被逐像素深度测试挡住的三角形。`allocatedBytes` 是 Vulkan 内存分配器管理的资源字节数，外部 CUDA 分配及驱动自身占用另计。

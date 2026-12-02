# RTAO / FSAO 改动审查（2026-11-28）

审查范围：工作区未提交改动，包括 RTAO（Progressive / Matched）、FSAO、共享时空滤波器 `AoSpatiotemporalFilter`、`RayTracingScene`（BLAS/TLAS）、`AoMetricsPass` + `GpuTimer`、`AoLab.cpp` 的接入、`tools/make_ao_test_scene.py`。

结论：当前构建可以编译运行；`-noTaa` 下自动导出正常（Sponza 室内相机，FSAO 对 64 spp 参考：MAE 0.050，bent 误差 5.0°，0.56 ms）。下面列出的问题均**尚未修复**。

---

## 需要修复

### 1. 开着 TAA（默认）时 Progressive RTAO 永远不收敛 —— 已复现

- 位置：[src/ao/RtaoTechnique.cpp:149](src/ao/RtaoTechnique.cpp:149)
- 原因：`HasStateChanged()` 比较的是 `matViewToClip`，它包含 TAA 每帧的抖动偏移，所以每帧都被判定为"相机变了"，`m_AccumulatedSamples` 每帧清零。
- 后果：
  - 参考图实际只有一帧的采样量（4–8 spp）。
  - 实时误差数据是在跟噪声比。
  - 自动截图 / `-metricsCsv` 在 [src/AoLab.cpp:1097](src/AoLab.cpp:1097) 和 [src/AoLab.cpp:1103](src/AoLab.cpp:1103) 等待 `IsConverged()`，于是一直卡住不退出。
  - Technique A 选 RTAO Progressive 时也一样。
- 实测：
  - `ao_lab.exe -refSamples 64 -refRaysPerFrame 8 -metricsCsv x.csv -screenshot x.bmp -screenshotFrames 60 -camera 9 1.6 -1.2 -4 3.5 1.5` → 90 秒超时（exit 124），没有截图也没有 CSV。
  - 同一命令加 `-noTaa -techA 9` → 正常退出（exit 0），CSV 写出。
- 修法：
  - 改用 `matViewToClipNoOffset` 比较。
  - 开启参考或 `-metricsCsv` 时自动关闭抖动，或者至少打一条警告。跨抖动帧累计出来的是抗锯齿后的参考，在边缘和单帧测试图对不齐，会污染误差数据。

### 2. 冻结期间移动相机，解冻后会把两个视角的结果混在一起

- 位置：[src/ao/RtaoTechnique.cpp:264-277](src/ao/RtaoTechnique.cpp:264)
- 原因：记录"上一帧状态"（`m_LastWorldToView` 等）的代码在 `frozen` 时也照常执行，冻结期间相机移动会被悄悄吸收。
- 后果：解冻后系统认为状态没变。
  - 未收敛：新视角的采样被叠加到旧视角的累计结果上。
  - 已收敛：一直显示旧视角的参考图，却拿去跟新视角的测试图比误差。
- 修法：冻结时不更新这些记录；或者加一个 dirty 标记，解冻时强制重置。

### 3. alpha-test 几何在 RTAO 里被当成实心遮挡物

- 位置：[src/rt/RayTracingScene.cpp:64-74](src/rt/RayTracingScene.cpp:64)；[shaders/ao/rtao_cs.hlsl:117](shaders/ao/rtao_cs.hlsl:117)
- 原因：`AlphaTested` 材质和不透明材质一起放进 BLAS，并且标成 `GeometryFlags::Opaque`，shader 里又用了 `RAY_FLAG_FORCE_OPAQUE`。
- 后果：G-buffer 里已经被 alpha 裁掉的树叶、链条，在光追里仍然挡光，Sponza 植物附近的参考图会偏暗。作为 ground truth，这是系统性偏差。
- 修法（二选一）：
  - 正式修：对 alpha-test 几何去掉 Opaque 标记，在 `RayQuery` 的候选命中循环里采样 alpha 再判断（需要 UV 和材质数据）。
  - 先凑合：在 README 里注明这一限制，测量时用 ROI 避开这些区域。

---

## 次要问题和建议

| # | 位置 | 问题 | 建议 |
|---|---|---|---|
| 4 | [shaders/ao/rtao_cs.hlsl:108](shaders/ao/rtao_cs.hlsl:108) | R2 序列用 `float(s) * α` 计算。Matched 模式下 `s = frameIndex * rays` 一直增长，大约半小时后采样点只剩 1/128 的分辨率，低差异性逐渐退化 | 改成整数定点：`uint2(s * 3242174889u, s * 2447445413u)` 再乘以 2⁻³² |
| 5 | `RtaoTechnique::Settings::seed` / `UIData::RefSeed` | Technique A 选 RTAO Progressive 时，它和独立参考默认种子都是 0，结果完全相同，误差恒为 0，容易误读 | 参考 pass 的默认种子换一个值，或在 UI 里提示 |
| 6 | rtao / fsao shader | 半球建在法线贴图后的着色法线上，凹凸明显的表面会有一部分光线打到自身几何上 | 各技术都受影响，对比仍然公平；在文档里写明这是 AO 的定义选择 |
| 7 | [shaders/ao/ao_denoise_cs.hlsl:237](shaders/ao/ao_denoise_cs.hlsl:237) | 时域部分是固定 alpha 的指数平均，没有记录每像素历史长度，刚露出的区域会以 1 spp 噪声起步 | 目前够用，以后可以改成按历史长度自适应 alpha |
| 8 | [src/ao/AoSpatiotemporalFilter.cpp:184-186](src/ao/AoSpatiotemporalFilter.cpp:184) | 注释里留着 "Wait: doing spatial first or…" 这种自言自语 | 删掉，只保留结论：先空间、后时域 |
| 9 | [src/ao/RtaoTechnique.cpp:286](src/ao/RtaoTechnique.cpp:286)、[:312](src/ao/RtaoTechnique.cpp:312) | `SetOption("mode")` 用 `raysPerFrame == 4` 作魔法数字判断；UI 切换模式时直接覆盖用户设置的 rays/frame | 按模式分别保存 rays/frame，或者不自动改 |
| 10 | [src/ao/RtaoTechnique.cpp:87](src/ao/RtaoTechnique.cpp:87) | 热重载时 `CreatePipelines()` 会调用 `ResetHistory()`，改任何 shader（比如 FSAO）都会让参考重新累计 | 只在 RTAO 自己的 shader 变化时才重置，影响不大 |
| 11 | [src/ao/RtaoTechnique.cpp:157](src/ao/RtaoTechnique.cpp:157) | 没有 TLAS 时（例如场景没有实例）直接 return，不写输出，AO_BentNormal 会保留上一帧或未初始化的内容 | 早退前把输出清成 V=1 |
| 12 | [src/AoLab.cpp:2533](src/AoLab.cpp:2533) | "Lighting (bent normals)" 面板的默认展开被去掉了，跟本次功能无关 | 确认一下是不是故意的 |
| 13 | [src/AoLab.cpp](src/AoLab.cpp) CSV 导出 | 只要某个 slot 没有有效数据，状态就显示 "CSV export failed"，看不出原因 | 区分"写文件失败"和"数据未就绪" |

---

## 已核对、没发现问题的部分

- C++ 与 HLSL 常量缓冲区结构体对齐一致：`FsaoConstants` 末尾的 `float3` 和 `AoMetricsConstants` 的 `uint3` 都没有跨 16 字节边界。
- BLAS 的索引和顶点偏移计算与 Donut-Samples `rt_shadows` 一致；Donut 的 Scene 在支持光追时会给缓冲设置 `isAccelStructBuildInput`。
- 时域重投影在 TAA 抖动下是正确的：当前帧和上一帧各自带着各自的抖动。
- 深度线性化 `zNear / depth` 与 `perspProjD3DStyleReverse`（reverse-Z、无限远平面）一致；抖动矩阵不影响 `[3][2]`。
- 误差回读的环形缓冲区读的是 4 次之前那份数据，Donut 最多 2 帧在途，足够安全；导出时的 `ReadbackSync` 在 `waitForIdle` 后读取最新一份。
- `GpuTimer` 的 ring 逻辑、只在重建 technique 时 `Reset()`，没有问题。
- FSAO 成对方向（共享余弦仰角，方位角相差 π）和 k²/n² 步长的实现与注释描述一致。
- `make_ao_test_scene.py` 中"墙根处 V 约 0.5、x > 半径处 V = 1"的预期正确。

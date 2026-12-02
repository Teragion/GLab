# XeGTAO bent normal 笔记：屏幕边缘、uniform 加权与切片采样

> 交互图：[xegtao_bent_normal_interactive.html](xegtao_bent_normal_interactive.html)（用浏览器直接打开）
> 数值验证脚本：[tools/xegtao_bent_normal_check.py](../tools/xegtao_bent_normal_check.py)（下文的数字都可以用它复现）

## 0. 结论速览

| 现象 | 原因 | 处理 |
|---|---|---|
| 屏幕边缘 bent normal 与 AO 有系统性偏差（cosine 和 uniform 都有） | 屏幕 XY 上均匀取 φ，投影到垂直 V 的平面后不再均匀 | `XEGTAO_SLICE_VIEW_TANGENT`，或 `SCREEN_XY_JACOBIAN` |
| 改成 uniform 加权后 bent normal 仍有 bias，越靠边越大 | 切片累加时还乘着 `projectedNormalVecLength`（\|n_p\|） | uniform 下去掉 \|n_p\| |
| uniform bent normal 在掠射区域（常见于屏幕边缘）有噪点，AO 却正常 | 单切片的 uniform bent 函数在 φ 上不平滑，少量切片积不准 | 增加切片数，或按 N·V 自适应切片数；切片偏移改成 Bayer 交错 |
| uniform 对贴近切平面的 horizon 误差特别敏感 | 切平面附近 uniform 权重最大，cosine 权重趋于 0 | 用精确 acos，或把 h 夹到 n±π/2；深度渲染留 guard band |

下文用到的符号：

- `V`：从像素指向相机的单位向量，即代码里的 `viewVec`
- `N`：表面法线
- `o`：切片方向，垂直于 V 的单位向量，即代码里的 `orthoDirectionVec`
- `θ`：切片内从 V 量起的角度，朝 +o 为正
- `n`：切片内投影法线 `n_p` 的角度
- `h0 ≤ 0 ≤ h1`：两侧的 horizon 角
- `α`：N 与 V 的夹角

---

## 1. 项目里已有的处理（[shaders/ao/xegtao_cs.hlsl](../shaders/ao/xegtao_cs.hlsl)）

| 处理 | 位置 | 作用 |
|---|---|---|
| `XEGTAO_SLICE_VIEW_TANGENT` | `AoLab_XeGTAO_MainPass`，切片方向部分 | 在垂直 V 的平面内均匀取方位角，再用透视投影的导数精确求出屏幕上的步进方向和长度（见 §7） |
| `XEGTAO_SLICE_SCREEN_XY_JACOBIAN` | 同上 | 保留屏幕 XY 步进，每个切片乘以雅可比 `|Vz| / |o_raw|²` |
| `XEGTAO_BOUNDS_DISCARD` | step 循环 | 屏幕外的 sample 权重设为 0，horizon 退回切平面。不这样做的话，PointClamp 会读到边缘像素的深度，产生假遮挡 |
| 天空深度改成 65000 | `AoLab_LinearizeWorkingDepth` | 原来 -INF 会被 clamp 成 0，天空变成相机原点处的遮挡物 |
| bent normal 累加 | 切片循环末尾 | `(o*t0 + V*t1) * projectedNormalVecLength * sliceWeight`（**cosine 专用**） |

雅可比的推导：从屏幕 XY 平面到垂直 V 的平面做正交投影，这个线性映射的行列式是 `|Vz|`。对二维线性映射 A 有 `dψ/dφ = det(A) / |A·d|²`，所以 `dψ/dφ = |Vz| / |o_raw|²`。

---

## 2. 切片测度：切片是"橘子瓣"，不是平的半圆

GTAO 的所有切片平面都经过 V 轴。在方向球上，它们就像橘子瓣，在 V 处汇合，在 θ=±90°（赤道）处最宽。所以立体角测度是：

```
dω = |sinθ| dθ dφ,   φ ∈ [0, π)
```

这个测度要求 **φ 在垂直于 V 的平面内均匀分布**，view-tangent 模式满足这一点。

### 2.1 单个切片积分不到 N

一个切片的积分结果一定落在 `span(o, V)` 这个平面里，而 N 一般不在这个平面里。即便只看平面内的方向，结果也不指向 n_p：未遮挡的弧 `[n−90°, n+90°]` 本身对称，但 `|sinθ|` 权重不对称。n>0 时，+o 一侧完整覆盖了最宽的 +90° 赤道，−o 一侧碰不到 −90°，所以"质心"被拉向 +o 一侧。

| 切片内 n | uniform 单切片 bent 角度 | cosine 单切片 bent 角度 |
|---|---|---|
| 0° | 0° | 0° |
| 15° | 28.7° | 28.2° |
| 30° | 51.9° | 49.1° |
| 60° | 80.4° | 73.9° |

**所有切片加起来**才等于 N。各个瓣拼起来正好是完整的半球，整体积分是各瓣贡献之和。所以调试时不要逐个切片检查"bent 是否指向 n_p"，要检查求和、归一化之后的结果是否等于 N。

---

## 3. cosine 与 uniform 的单切片公式

### 3.1 cosine 加权（XeGTAO 原版）

`n·ω = |n_p| · cos(θ − n)`，所以 **|n_p| 是被积函数的一部分**，必须乘上：

```
visibility_slice = |n_p| · Σ_{h∈{h0,h1}} (cos n + 2h·sin n − cos(2h − n)) / 4
bent_slice       = |n_p| · (o·t0 + V·t1)
t0 = (6 sin(h0−n) − sin(3h0−n) + 6 sin(h1−n) − sin(3h1−n) + 16 sin n − 3(sin(h0+n) + sin(h1+n))) / 12
t1 = (−cos(3h0−n) − cos(3h1−n) + 8 cos n − 3(cos(h0+n) + cos(h1+n))) / 12
```

### 3.2 uniform 加权

被积函数里没有 `n·ω`，所以**不能乘 |n_p|**。由于 acos 的值域，`h0 ≤ 0 ≤ h1` 总是成立：

```hlsl
lpfloat t0 = (h0 + h1) * 0.5 - (sin(2*h0) + sin(2*h1)) * 0.25;   // 沿 orthoDirectionVec
lpfloat t1 = (sin(h0)*sin(h0) + sin(h1)*sin(h1)) * 0.5;          // 沿 viewVec
localBentNormal = (orthoDirectionVec * t0 + viewVec * t1) * sliceWeight;  // Jacobian 权重仍然保留
// uniform visibility：每个切片 (2 - cos(h0) - cos(h1)) / 2，同样不乘 |n_p|
```

这组公式已经用 brute-force 半球积分验证过。无遮挡时，单切片的结果是 `t = (n + sin2n / 2, cos²n)`。

### 3.3 误乘 |n_p| 造成的 bias

无遮挡平面，view-tangent 采样，bent normal 与 N 的夹角：

| α | cosine×\|n_p\| | uniform×\|n_p\|（错误） | uniform（正确） |
|---|---|---|---|
| 20° | 0 | 0.30° | 0 |
| 40° | 0 | 2.17° | 0 |
| 60° | 0 | 5.58° | 0 |
| 75° | 0 | 6.50° | 0 |

偏差方向是远离 V（更掠射）。原理：垂直于倾斜方向的切片（`n_s ≈ 0`，`|n_p| = cosα`）只贡献沿 V 的分量，是它们把结果"拉回来"的；乘上 |n_p| 会把这些切片压小。α 越大偏差越大，所以看起来像屏幕边缘问题，但它跟 φ 分布无关，view-tangent 和 Jacobian 都修不掉。

另外，`projectedNormalVecLength = lerp(len, 1, 0.05)` 这个 hack 只在乘 |n_p| 时才起作用。对 cosine 有约 0.1–0.4° 的影响；去掉 |n_p| 之后它也就不影响 uniform bent 了。

---

## 4. 为什么无遮挡平面上 uniform bent 有噪点，AO 却没有

有限个切片求和，本质上是对关于 φ 的函数 `f(φ)`（周期为 π）做数值积分。N 个等距切片会把频率为 N 的倍数的谐波折叠成误差。所以准不准，取决于 f 的谐波衰减得有多快。

### 4.1 cosine：严格只含一阶谐波

`ω(ω·N)` 在 ω→−ω 下不变，所以 N 这一侧半圈的积分等于整圈积分的一半，**半球边界从结果里消失**：

```
f_cos(φ) = ½ ∮ ω ωᵀ |sinθ| dθ · N = (4/3)(o·N) o + (2/3)(V·N) V
```

这是 o 的二次式，只含 DC 和 `cos2φ / sin2φ`。等距切片满足 `Σ o oᵀ = (切片数/2) · I⊥`，所以**任意 ≥2 个等距切片都严格得到 (2/3)·N·π**，与旋转偏移无关。系数 4/3 和 2/3 也解释了 §2.1 里单切片指向 `atan(2·tan n)` 的现象。

### 4.2 uniform：边界留在了结果里

`ω` 在 ω→−ω 下变号，整圈积分恒为 0，用不上上面的对称性：

```
f_uni(φ) = (n + sin2n / 2) · o + cos²n · V,   其中 n(φ) = atan2(sinα·cosφ, cosα)
```

atan 不是三角多项式，展开后有无穷多阶谐波。α 越大，`tanα·cosφ` 随 φ 变化越剧烈，高阶谐波越强。

各阶谐波幅值（沿法线倾斜方向的分量，α=65°）：

| 谐波 k | 0（均值） | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| uniform | 0.906 | 0.355 | 0.065 | 0.021 | 0.0074 |
| cosine | 0.604 | 0.302 | 0 | 0 | 0 |

2 个切片吃到 k=2 的误差，4 个切片吃到 k=4 的，差了将近 9 倍。这就是"切片数从 2 加到 4 噪点就消失"的原因。

### 4.3 visibility 为什么不受影响

无遮挡时，uniform visibility 每个切片恒等于 1，是一条平线。cosine visibility 的变化也很小。只有 bent 向量会在不同的切片平面之间转来转去。

### 4.4 噪点大小（3 个切片，每帧随机旋转，RMS 角误差）

| 无遮挡平面 α | uniform bent | cosine bent | uniform visibility 标准差 |
|---|---|---|---|
| 40° | 0.38° | 0 | 0 |
| 65° | 4.5° | 0 | 0 |
| 80° | 11.7° | 0 | 0 |

**公式本身没有错**：φ 积分完整时，uniform 严格得到 πN。问题完全出在用少量切片去近似这个积分。

---

## 5. 采样方向上能做的改进

### 5.1 按 N·V 自适应切片数（推荐）

噪声几乎全部来自掠射区域。下表是未降噪时的原始 RMS 角误差（无遮挡平面，uniform bent，每帧随机旋转）：

| 切片数 \ α | 20° | 30° | 40° | 50° | 60° | 65° | 80° |
|---|---|---|---|---|---|---|---|
| 2 | 0.41° | 1.37° | 3.21° | 6.14° | 10.3° | 12.8° | 21.0° |
| 3 | 0.01° | 0.09° | 0.38° | 1.20° | 3.06° | 4.5° | 11.9° |
| 4 | — | — | 0.05° | — | — | 1.75° | 7.1° |

降噪 1 pass 大约能再降到原来的 1/4（§5.2），所以阈值需要按实际能接受的残差来调。一个起点：

```hlsl
lpfloat NdotV = abs(dot(viewspaceNormal, viewVec));
lpfloat sliceCount = NdotV > 0.8 ? 2 : (NdotV > 0.55 ? 3 : 4);   // α < 37° 用 2，α < 57° 用 3，其余用 4
```

掠射区域在屏幕上是成片出现的，所以分支发散很小。XeGTAO 只展开 step 循环，切片循环本来就没有展开。

还有一个不加开销的选择：减少 step、增加切片，比如把 2×4 改成 4×2。在空旷平面上，bent 噪声只取决于切片数，step 数只影响 horizon 的精度。

### 5.2 切片偏移改用 Bayer 交错（免费）

XeGTAO 用 Hilbert 曲线加 R2 序列给每个像素的切片旋转一个偏移，但不保证相邻像素的偏移互补。改成 Bayer 图案后，一个 2×2 块里的偏移正好是 {0, ¼, ½, ¾}，降噪器的 3×3 核一平均，就近似于 8 个等距方向。

```hlsl
// 只换切片的偏移（noise.x），step 的偏移（noise.y）继续用 R2
static const float bayer2[4] = { 0, 2, 3, 1 };
float sliceNoise = frac((bayer2[(pix.x & 1) + 2 * (pix.y & 1)] + 0.5) / 4 + frameIndex * 0.618034 / 4);
```

无遮挡平面，α=65°，RMS 角误差：

| 配置 | 原始 | 降噪 1 pass | 降噪 2 pass |
|---|---|---|---|
| 2 切片，Hilbert R2 | 12.9° | 3.0° | 1.5° |
| 2 切片，Bayer 2×2 | 13.0° | 1.9° | 0.8° |
| 4 切片，Hilbert R2 | 1.7° | 0.40° | 0.20° |
| 4 切片，Bayer 2×2 | 1.7° | 0.24° | 0.10° |

关掉降噪器时会看到 2×2 的格子图案。

### 5.3 试过但不建议的方向

- **按法线倾斜方向固定切片角度**：噪声没了，但变成固定的 bias。2 个切片在 α=65° 时，最好的角度也有 8.5° 的偏差，而且 TAA 没法再把它平均掉。
- **把 φ 按法线方向做非均匀分布再加权**（`φ = ψ + atan2(sin s, k·cos s)`，k 取 cosα、√cosα 或 1/cosα）：在某些角落场景下误差能从 3.9° 降到 0.6°，但在平面和另一些角落场景下会翻倍甚至更多。
- **控制变量**：解析的无遮挡项是 `∫ω dω = πN`，可以只对"实际结果减去无遮挡结果"这部分采样。平面上噪声归零，但角落场景下最多会变差 2 倍以上，需要按 visibility 门控 `beta = saturate((vis − 0.9) / 0.1)` 才不会变差。因为实现复杂，暂未采用。

---

## 6. 其他可能的残余问题

### 6.1 uniform 对贴近切平面的 horizon 误差敏感得多

只把一侧 horizon 抬高 ε，bent normal 与 N 的夹角：

| | ε=1° | ε=3° |
|---|---|---|
| cosine | 0.007° | 0.06° |
| uniform | 0.58° | 1.73° |

管线里会造成这种单侧误差的来源：

- **FastACos 不一致**：`n` 用 `FastACos` 算，`lowHorizonCos` 用精确的 `cos(n±π/2)`，最后 `h` 又用 `FastACos` 反算。无遮挡时 h 也不等于 n±π/2，在 uniform 下单这一项就有 0.1–0.56° 的偏差。建议 uniform 路径用精确的 `acos`，或者至少把 h 夹到 `[n−π/2, n+π/2]`。
- 斜平面上的深度 MIP 采样误差（`DepthMIPSamplingOffset`、MIP filter 模式）。
- falloff 是在 cos 空间里做 lerp：`lerp(lowHorizonCos, shc, weight)`。
- `DISCARD` 默认屏幕外没有遮挡，屏幕外如果真有物体，靠边一侧会偏。

### 6.2 只集中在最外面几十个像素的噪点

- `DISCARD` 时，朝边框方向的切片，horizon 搜索被截短的长度取决于当次随机的 φ，于是这部分也变成随机的。根本的解决办法是渲染深度时留 guard band。
- 相机转动时，新像素总是从屏幕边缘进来，那里 TAA 的历史帧最少。
- XeGTAO 降噪器在边框处用的是 clamp 采样，有效邻居变少。降噪参数是按 AO 的噪声水平调的，bent normal 可能需要单独多一次降噪 pass。
- 如果用的是 Jacobian 模式，`|Vz|/|o|²` 在边缘起伏很大，相当于重要性权重，会额外放大方差。view-tangent 模式没有这一项。

**自检方法**：输出每个像素的 `acos(dot(N,V))`，和 bent normal 帧间差异的图对比。如果噪声跟着 α 走，就是 §4；如果只集中在最外圈，就是 §6.2。

---

## 7. `XEGTAO_SLICE_VIEW_TANGENT` 中 z 的作用

```hlsl
const float2 dImg = (tF.xy * pixCenterPos.z - pixCenterPos.xy * tF.z) / (pixCenterPos.z * pixCenterPos.z);
const float2 omegaF = (effectRadius * dImg) / consts.NDCToViewMul_x_PixelSize;
```

视空间中点 P 投影到成像平面的坐标是 `x = P.xy / P.z`。沿 3D 切片方向 t 走 ε：

```
x(ε) = (P.xy + ε·t.xy) / (P.z + ε·t.z)
dx/dε |ε=0 = (t.xy·P.z − P.xy·t.z) / P.z²  =  (t.xy − x·t.z) / P.z
```

两项各自的含义：

1. **整体除以 z：近大远小。** 原版 `screenspaceRadius = effectRadius / (z · NDCToViewMul_x_PixelSize.x)` 里也有这一项。
2. **`−x·t.z`：沿深度方向移动时，投影点会在屏幕上径向移动。** t 垂直于 V 而不是垂直于相机光轴，所以一般带有 z 分量。往远处走时投影点朝消失点收缩，往近处走时朝外扩张，量正比于像素离屏幕中心的位置 x。屏幕中心这一项消失，屏幕边缘它占的比重最大。原版 `omega = (cosφ, −sinφ)·r` 完全忽略了这一项，这正是原版在屏幕边缘 φ 分布不均匀的根源。

补充：

- **方向是精确的。** 切片平面同时包含 P 和 V，而 V 指向相机，所以平面经过相机中心，投影到屏幕上是一条过当前像素的直线。±omega 两侧的搜索都在这条线上。
- **长度只是在中心点做的线性近似。** 远离相机的一侧（t.z>0）实际投影比 omega 短，超出 effectRadius 的部分会被 3D 距离的 falloff 权重压成 0，结果没问题。靠近相机的一侧实际投影比 omega 长，会少搜一点远处的遮挡。只要 `R·|t.z| ≪ z` 就可以忽略。

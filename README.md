# AO Lab

Real-time AO test bed built on [NVIDIA Donut](https://github.com/NVIDIA-RTX/Donut). The plan is in [AO_LAB_PLAN.md](AO_LAB_PLAN.md).
Done so far: stage 0 (baseline), stage 0.5 (shader hot reload) and stage 1 (AO framework + debug views).

## Build

```powershell
git submodule update --init --recursive
cmake -S . -B build -G "Visual Studio 18 2026" -A x64
cmake --build build --config Release --target ao_lab --parallel
```

Media: `media/glTF-Sample-Assets` is a sparse clone of KhronosGroup/glTF-Sample-Assets (Sponza, BrainStem, DamagedHelmet, FlightHelmet):

```powershell
git clone --filter=blob:none --sparse --depth 1 https://github.com/KhronosGroup/glTF-Sample-Assets media/glTF-Sample-Assets
git -C media/glTF-Sample-Assets sparse-checkout set Models/Sponza Models/BrainStem Models/DamagedHelmet Models/FlightHelmet
```

`-DAO_LAB_BUILD_FEATURE_DEMO=ON` also builds the unmodified Donut-Samples `feature_demo` (from `reference/Donut-Samples`) for parity checks.

## Layout

| Path | Contents |
|---|---|
| `src/AoLab.cpp` | App, derived from Donut-Samples `feature_demo/FeatureDemo.cpp` |
| `src/ao/` | `IAoTechnique` interface, `None`, `Donut SSAO` wrapper, `AoConvertPass` |
| `src/debug/AoDebugPass.*` | Full-screen AO debug views and the A/B split compose pass |
| `src/lighting/AoLabLightingPass.*` | Copy of Donut's `DeferredLightingPass`; reads visibility from `AO_BentNormal.w` |
| `src/hotreload/ShaderHotReload.*` | Shader file watcher + runtime ShaderMake + staging install |
| `cmake/compileshaders.cmake` | Copy of Donut's helper; also exports the ShaderMake command for hot reload |
| `shaders/ao_lab_cb.h` | Constant buffers shared by C++ and HLSL |
| `shaders/{ao,debug,lighting}/` | HLSL, compiled by ShaderMake to `bin/shaders/ao_lab/{dxil,spirv}` |

All techniques write `AO_BentNormal` (RGBA16F, full res): `xyz` = world-space bent normal, `w` = cosine-weighted visibility.

## Shader hot reload

Save any file under `shaders/` and the app recompiles and reloads it, usually within half a second. Ctrl+R or the
**Recompile** button in the AO Lab panel forces a compile.

- CMake writes the exact ShaderMake command of each platform/config to `bin/shaders/ao_lab_shaders_<dxil|spirv>_<Config>.args`.
- The app re-runs it with `--out` redirected to `bin/shaders/ao_lab/<platform>_staging`. ShaderMake only recompiles shaders whose
  source or `#include`d files changed.
- On success, changed `.bin` files are copied into `bin/shaders/ao_lab/<platform>` and the AO Lab passes are rebuilt
  (each new pass replaces the old one only if it loaded correctly).
- On a compile error nothing is installed: rendering continues with the last good shaders and a **Shader Errors** window
  shows file, line, message and the offending source line. Fixing the file recovers automatically.
- Only `shaders/shaders.cfg` (AO Lab shaders) is hot-reloaded. Donut's own shaders still need **Reload Shaders** after a rebuild.
- Debug builds compile shaders with `--embedPDB -O0` for source-level debugging in RenderDoc/PIX.
- The app keeps rendering while unfocused (so edits show up while the editor has focus); toggle in the AO Lab panel.

## Command line

| Option | Effect |
|---|---|
| `-vk` / `-dx12` | Graphics API (default DX12) |
| `-debug` | D3D12 debug layer / Vulkan validation + NVRHI validation |
| `-techA <n>`, `-techB <n>` | Technique id: 0 None, 1 Donut SSAO (others: later stages) |
| `-optA key=value`, `-optB key=value` | Technique option. Donut SSAO: `amount`, `surfaceBias`, `powerExponent`, `backgroundViewDepth`, `directional` (0/1), `bentNormalK` |
| `-split` | A/B split screen |
| `-view <n>` | Debug view: 0 lit, 1 visibility, 2 bent normal, 3 bent-vs-N angle, 4 visible cone half-angle, 7 G-buffer normal (5/6 need the stage 5 reference) |
| `-radius <m>` | Shared world-space AO radius |
| `-camera px py pz tx ty tz` | First-person camera at p looking at t |
| `-screenshot <file.bmp>` | Save the frame (no UI) after `-screenshotFrames <n>` frames (default 120) or `-screenshotTime <s>` seconds, then exit |
| `-screenshotUI` | Include the ImGui windows in the auto-screenshot |
| `-noShaderWatch` | Start with the shader file watcher off (Ctrl+R still works) |
| `-log <file>` | Write log messages to a file (no message boxes) |

Example: interior Sponza, Donut SSAO directional occlusion vs scalar, bent-normal angle view:

```powershell
bin\ao_lab.exe -camera 9 1.6 -1.2 -4 3.5 1.5 -view 3 -split -optA directional=1 -techB 1
```

## Licenses

Donut / Donut-Samples: MIT. XeGTAO: MIT (Intel). Code copied from Donut keeps its original header.
RTXPT code (later stages, `borrowed/rtxpt/`) is under the NVIDIA RTX SDKs License, not MIT.

<p align="center">
  <img src="cc.png" />
</p>

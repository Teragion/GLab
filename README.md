# AO Lab

Real-time AO test bed built on [NVIDIA Donut](https://github.com/NVIDIA-RTX/Donut). The plan is in [AO_LAB_PLAN.md](AO_LAB_PLAN.md).
Done so far: stage 0 (baseline) and stage 1 (AO framework + debug views).

## Build

```powershell
git submodule update --init --recursive
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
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
| `shaders/ao_lab_cb.h` | Constant buffers shared by C++ and HLSL |
| `shaders/{ao,debug,lighting}/` | HLSL, compiled by ShaderMake to `bin/shaders/ao_lab/{dxil,spirv}` |

All techniques write `AO_BentNormal` (RGBA16F, full res): `xyz` = world-space bent normal, `w` = cosine-weighted visibility.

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
| `-screenshot <file.bmp>` | Save the frame (no UI) after `-screenshotFrames <n>` frames (default 120), then exit |
| `-log <file>` | Write log messages to a file (no message boxes) |

Example: interior Sponza, Donut SSAO directional occlusion vs scalar, bent-normal angle view:

```powershell
bin\ao_lab.exe -camera 9 1.6 -1.2 -4 3.5 1.5 -view 3 -split -optA directional=1 -techB 1
```

## Licenses

Donut / Donut-Samples: MIT. XeGTAO: MIT (Intel). Code copied from Donut keeps its original header.
RTXPT code (later stages, `borrowed/rtxpt/`) is under the NVIDIA RTX SDKs License, not MIT.

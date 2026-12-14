# AO Lab

Real-time AO test bed built on [NVIDIA Donut](https://github.com/NVIDIA-RTX/Donut).
Done so far: stage 0 (baseline), stage 0.5 (shader hot reload), stage 1 (AO framework + debug views), stage 2 (XeGTAO), stage 3 (environment + local lights), stage 4 (bent-normal lighting), stage 5 (RTAO Progressive/Matched reference + GPU error metrics/CSV + GPU timers), and stage 6 (FSAO, CORTAO). The other techniques originally planned for stage 6 (Crytek SSAO, normal-oriented hemisphere SSAO, HBAO, RTXPT GTAO, SSDO, AMD CACAO) are deferred and kept only as notes for later.

## Build

```powershell
git submodule update --init --recursive
cmake -S . -B build -G "Visual Studio 18 2026" -A x64
cmake --build build --config Release --target ao_lab --parallel
```

The `donut-shader` target manages GLab's Donut shader patches and deploys framework binaries to `bin/shaders/framework/<platform>`. For Vulkan it applies `cmake/donut-shader/patches/ssao-rgba16f.patch` to build-directory copies of the SSAO compute and blur shaders. Both backends use Donut's `SsaoPass`, and the build leaves the submodule clean.

Media: `media/glTF-Sample-Assets` is a sparse clone of KhronosGroup/glTF-Sample-Assets (Sponza, BrainStem, DamagedHelmet, FlightHelmet):

```powershell
git clone --filter=blob:none --sparse --depth 1 https://github.com/KhronosGroup/glTF-Sample-Assets media/glTF-Sample-Assets
git -C media/glTF-Sample-Assets sparse-checkout set Models/Sponza Models/BrainStem Models/DamagedHelmet Models/FlightHelmet
```

`-DAO_LAB_BUILD_FEATURE_DEMO=ON` also builds the unmodified Donut-Samples `feature_demo` (from `reference/Donut-Samples`) for parity checks.

### Upgrading Donut

GLab pins an official Donut commit in `external/donut`. Run the following steps from the GLab root when updating that pin.

1. Check `git -C external/donut status --short`. If an older GLab build left the two SSAO edits, verify the diff matches the patch and run `git -C external/donut apply -R ../../cmake/donut-shader/patches/ssao-rgba16f.patch` once.
2. Run `git -C external/donut fetch origin --tags`, then `git -C external/donut switch --detach <tag-or-commit>` and `git -C external/donut submodule update --init --recursive`.
3. Inspect the directional UAV declarations in `ssao_compute_cs.hlsl` and `ssao_blur_cs.hlsl` against the textures bound by `SsaoPass` and GLab. Refresh the patch if needed. Once upstream covers both writes, remove the SSAO patch and its registration in `cmake/donut-shader/CMakeLists.txt`.
4. Configure and build Release using the commands above. Check the compiled framework SPIR-V for both compute and blur (directional `Rgba16f`, scalar `R8`). Compare DX12 and Vulkan captures at the same Sponza camera and frame count with `-techA 1 -optA directional=1 -view 2` for bent normals and `-techA 1 -optA directional=0 -view 1` for scalar visibility.
5. Commit the new `external/donut` pin in GLab together with any patch and build changes.

## Layout

| Path | Contents |
|---|---|
| `src/AoLab.cpp` | App, derived from Donut-Samples `feature_demo/FeatureDemo.cpp` |
| `src/ao/` | `IAoTechnique` interface, `None`, `Donut SSAO`, `XeGtaoTechnique`, `RtaoTechnique`, `FsaoTechnique`, `CortaoTechnique`, shared `AoSpatiotemporalFilter`, `AoConvertPass` |
| `src/rt/RayTracingScene.*` | Per-mesh BLAS and scene TLAS for inline `RayQuery` |
| `src/metrics/` | `AoMetricsPass` (GPU error reduction, ROI, CSV export) and `GpuTimer` (`nvrhi::ITimerQuery`) |
| `src/debug/AoDebugPass.*` | Full-screen AO debug views (including reference diff views 5/6) and the A/B split compose pass |
| `src/lighting/AoLabLightingPass.*`, `shaders/lighting/` | Copy of Donut's `DeferredLightingPass` reading `AO_BentNormal`; bent-normal lighting switches (`ao_lighting.hlsli`) |
| `src/preset/LabPreset.*` | Experiment presets (JSON) and batch plans: parsing, merging, file naming, batch metrics CSV |
| `presets/`, `batches/` | Example presets and batch plans |
| `docs/` | Notes and studies: XeGTAO bent normals, CORTAO vs XeGTAO survey (`cortao_vs_xegtao_report.md`, scripts in `tools/report_cortao_gtao/`, batches in `batches/report_cortao_gtao/`), CORTAO bias / bent normal noise / cost vs GTAO and RTAO (`cortao_bias_perf_report.md`, `tools/report_cortao_bias/`, `batches/report_cortao_bias/`) |
| `src/hotreload/ShaderHotReload.*` | Shader file watcher + runtime ShaderMake + staging install |
| `src/env/EnvironmentProbe.*`, `shaders/env/` | Environment IBL probe (procedural sky or latlong HDR) and HDR background |
| `media/env/`, `tools/make_test_env.py`, `tools/fetch_env_maps.py` | Environment maps: a generated synthetic test environment, plus two Poly Haven CC0 HDRIs fetched by the script (not in git, see `media/env/README.md`) |
| `tools/make_ao_test_scene.py`, `tools/make_ao_analytic_scene.py`, `tools/ao_analytic.py`, `tools/check_ao_analytic.py` | Synthetic test scenes (generated into git-ignored `media/ao_test_*/`) and the analytic visibility checker |
| `tools/fetch_test_scenes.py`, `tools/convert_obj_to_gltf.py` | Fetch Bistro and San Miguel into git-ignored `media/bistro/`, `media/san_miguel/`; OBJ -> glTF conversion with Blender plus MASK alpha modes for cutout foliage |
| `cmake/compileshaders.cmake` | Copy of Donut's helper; also exports the ShaderMake command for hot reload |
| `shaders/ao_lab_cb.h` | Constant buffers shared by C++ and HLSL |
| `shaders/{ao,debug,lighting}/` | HLSL, compiled by ShaderMake to `bin/shaders/ao_lab/{dxil,spirv}` |
| `shaders/ao/xegtao_cs.hlsl` | XeGTAO adapter: Donut bindings around `shaders/xegtao/XeGTAO.hlsli` |
| `shaders/xegtao/` | Unmodified copies of Intel XeGTAO `XeGTAO.h` / `XeGTAO.hlsli` (MIT, commit a5b1686) + `LICENSE.txt` |
| `shaders/ao/cortao_cs.hlsl` | CORTAO adapter: Donut bindings around `shaders/cortao/` (Shader Model 6.7) |
| `shaders/cortao/`, `media/cortao/` | Carbon Engine CORTAO v1.0.0 (MIT, commit ac41967), modified for left-handed / row-vector view space and a world-space radius; bent normal LUTs (`tables/`) and occluder LUTs (`media/cortao/`) |

All techniques write `AO_BentNormal` (RGBA16F, full res): `xyz` = world-space bent normal, `w` = cosine-weighted visibility.

## XeGTAO

`XeGtaoTechnique` runs XeGTAO's pass chain (prefilter depth MIPs, main pass, denoise, then unpack to `AO_BentNormal`) on
Donut's G-buffer. XeGTAO's two headers are copied unmodified into `shaders/xegtao/` (origin noted at the top of each
file); there is no XeGTAO submodule.

- **Donut conventions:** Donut uses reverse-Z with an infinite far plane, so `viewZ = zNear / ndcDepth`. The TAA jitter is
  folded into `NDCToViewAdd`. The **Convention checks** in the panel compare XeGTAO's reconstructed positions and normals
  with Donut's (relative position error < 1e-5).
- **Depth MIP source:** XeGTAO's weighted prefilter, farthest (far HiZ) or nearest (near HiZ, as in RTXPT Intro).
- **Precision:** fp16 (XeGTAO default, R16F working depth) or fp32. Vulkan always uses fp32, because SPIR-V has no
  16-bit float textures.
- **Ground-truth mode** sets RadiusMultiplier 1, FinalValuePower 1, FalloffRange 0.1, which removes XeGTAO's tuning for
  comparisons against RTAO. XeGTAO's built-in heuristics (small-radius fade, the 0.05 slope fudge) stay on.
- **Temporal noise** off freezes the noise for deterministic A/B captures.
- **Uniform bent normal** (`bentWeight=1`) replaces the cosine-weighted per-slice bent normal integral with the
  uniform-weighted one (`docs/xegtao_bent_normal_notes.md`, section 3.2); visibility stays cosine-weighted.
  **Slices** (`slices`, 0 = the quality level's) overrides the slice count; the step count stays that of the quality
  level's entry point (2 for Low / Medium, 3 for High / Ultra).

## CORTAO

`CortaoTechnique` runs the Carbon Engine CORTAO passes (packed depth + normal prepass with MIPs, main pass, optional
CORTAO filter, optional shared spatiotemporal filter) and writes `AO_BentNormal` directly. The shaders need Shader
Model 6.7 for integer-texture `SampleLevel` / `Gather` (`-m 6_7` on the CORTAO lines of `shaders.cfg`).

- **Conventions:** the copy in `shaders/cortao/` is modified to Donut's left-handed, row-vector view space (+Z away from
  the camera); `CORTAOParameters.h` takes Donut's row-major projection matrices directly. Besides the sign changes, both
  orthonormal bases and the sphere-map normal encoding are singular at z = -1, which is where camera-facing directions sit in
  a left-handed view space, so they were adjusted (details in the file headers). Reverse-Z infinite far maps to
  `nearPlane = +INF`, `farPlane = zNear`. The **Convention checks** debug outputs compare CORTAO's unprojection and
  projection with Donut's (relative position error < 1e-6, round trip < 0.01 px).
- **Radius:** upstream uses a screen-space radius only (`maxScreenspaceRadiusHeightRatio`). With **World-space radius** on,
  the radius is `min(shared world radius, screen-space cap)`; the cap stays because the main pass needs radius < depth.
  The cap defaults to 0.2 x screen height and stays local on purpose: large-scale occlusion of indirect light is GI's job,
  and a screen-space method has to stay stable when nearby geometry changes a lot between frames. The price is that the cap
  also shrinks the radius close to the camera. **Reference cap (1.0)** (`refCap=1`) raises it so CORTAO reaches the world
  radius at close range, for comparisons with RTAO and the analytic scene at the same radius.
- **Bent normal weight** (`bentWeight`): upstream CORTAO sums the unoccluded cosine-distributed rays with equal weights,
  which is a cosine-weighted bent normal (0). 1 = uniform-weighted: every ray gets the uniform solid angle of its ring,
  written as "hemisphere - occluded rays" so that an unoccluded pixel returns the normal exactly; 2 = the same form with
  cosine weights. The bent normal LUTs of modes 1 / 2 are generated at start-up (`GenerateBentNormalLut`); the changes
  in `shaders/cortao/` are marked `GLab:`.
- **Lookup tables:** occluder LUTs (8/16/32 rays) and bent normal LUTs (8/16 rays) as upstream; **Lookup tables** off uses
  the analytic ray tests, which is how the LUT path was checked.
- Upstream's reference main pass `Deinterleave` omits the `& 0x5555` Morton step and only reaches 64 of the 256 pixels of a
  16x16 group; the adapter fixes it.

## Bent-normal lighting (AO Lab panel, Lighting)

Every switch is independent; the defaults reproduce Donut's original deferred lighting (N, specular * V, no multi-bounce).

- **Diffuse N -> B**: the diffuse probe and hemisphere ambient are looked up along `normalize(lerp(N, B, t))`.
- **Specular occlusion**: None / multiply V (Donut) / Lagarde (Frostbite) / cone intersection. The cone mode
  intersects the visible cone (axis B, `cos = sqrt(1 - V)`) with a specular cone (axis R, from roughness: simple or
  GGX half-maximum) using Oat & Sander's cap intersection.
- **Multi-bounce**: Jimenez 2016 cubic fit or `V / (1 - albedo (1 - V))`. **Specular energy compensation**:
  multi-scattering GGX (Fdez-Aguera 2019).
- **Direct light micro-shadowing** (experimental): direct light outside the visible cone is attenuated.
- **Material override**: global roughness / metalness, to see specular occlusion on any scene.
- **Lock exposure**: auto-exposure otherwise hides global brightness differences between switches.
- Debug views 9-11 show the terms: specular occlusion, diffuse visibility after multi-bounce, direct light kept.
- Known limitation: with narrow (low-roughness) lobes, cone-intersection SO and micro-shadowing are nearly binary at
  grazing angles. `cos = sqrt(1 - V)` makes the cone shrink quickly as V drops just below 1.

## Environment and lights

- **Environment IBL** (AO Lab panel, Environment): one global light probe holding only the distant environment (no scene
  geometry), so local occlusion comes from AO alone. Source: Donut's procedural sky (Settings window parameters; the sun
  disk is left out by default because the sun is already a directional light) or a latlong `.hdr` / `.exr` (files in
  `media/env/` or Browse...), with rotation about +Y and intensity. A compute shader writes a 512^2 cube, then Donut's
  `LightProbeProcessingPass` builds the diffuse map, GGX pre-filtered specular MIPs and BRDF LUT. The probe is regenerated
  only when the environment changes; intensity never triggers a regeneration. HDR maps can be drawn as the background.
- The hemisphere ambient (Settings > Ambient Intensity) now defaults to 0; the environment probe provides the ambient light.
  With Environment IBL off, the Feature Demo scene probes (Render Light Probe buttons) are used instead.
- **Lights** (AO Lab panel, Lights): enable/disable, position, color, intensity, range, spot cone angles, add point/spot
  lights at the camera, remove. The sun keeps Donut's CSM shadows; point and spot lights are unshadowed.
- `aolab_test_env.hdr` (512x256) comes from `python tools/make_test_env.py`: sky gradient, warm window (+X), blue panel (-X)
  and green strip (+Z), scaled to the level of the procedural sky.

## Analytic test scene

`python tools/make_ao_analytic_scene.py` writes `media/ao_test_analytic/ao_test_analytic.gltf` (git-ignored): eight tiles
whose cosine-weighted visibility is known in closed form for a hard radius of 0.5 m (`tools/ao_analytic.py`): spherical
bowls with V = 0.75 / 0.5 / 0.25 on their whole inner surface, a sphere on the floor, a zero-thickness floating disk and
60 / 90 / 120 degree V grooves. Camera presets 2-9 frame one tile each (preset 1 is an overview).

Capture view 1 with the test's camera and compare it with the analytic values:

```powershell
bin\ao_lab.exe media\ao_test_analytic\ao_test_analytic.gltf -noTaa -radius 0.5 -view 1 -camPreset 3 -techA 10 -screenshot bowl90.bmp
```

```powershell
python tools\check_ao_analytic.py bowl90 bowl90.bmp --label cortao --csv analytic.csv
```

The checker casts every pixel's primary ray through the analytic geometry, skips silhouettes and surfaces without an
analytic value, and prints bias / MAE / RMSE plus a profile over the distance to the contact point or crease. Converged
Progressive RTAO (1024 spp) matches the analytic values within 0.006 on every tile.

## Bistro and San Miguel

```powershell
python toolsetch_test_scenes.py
```

The script fetches both scenes into git-ignored folders and skips steps whose output already exists:

- **Amazon Lumberyard Bistro** (exterior and the cafe interior, CC BY 4.0, Amazon Lumberyard / NVIDIA ORCA) from
  [NVIDIA-RTX/RTXDI-Assets](https://github.com/NVIDIA-RTX/RTXDI-Assets): a sparse Git LFS checkout of `bistro/` (about
  2.3 GB) into `media/bistro/`. Needs git-lfs. AO Lab loads `media/bistro/bistro/bistro.gltf` unchanged.
- **San Miguel 2.1** (Guillermo M. Leal Llaguno, free for research and educational use with attribution) from the
  [McGuire Computer Graphics Archive](https://casual-effects.com/data): 535 MB OBJ zip into `media/san_miguel/`, converted
  by Blender (found on PATH or under Program Files, or `--blender`) to `san_miguel.gltf` (about 10 M triangles).
  `tools/convert_obj_to_gltf.py` then sets the 95 materials whose base color alpha has cutouts to `MASK`: the MTL has
  no `map_d`, so the importer leaves them opaque and the leaves render as solid quads. Nothing else is changed.

Each scene has six camera presets (keys 1-6) and a base preset (`presets/bistro_base.json`,
`presets/san_miguel_base.json`; Bistro uses the RTXDI sun direction). `batches/bistro_techniques.json` and
`batches/san_miguel_techniques.json` run the six views against six technique settings with a 256 spp reference (about a
minute each); some views set a metrics ROI on their subject (terrace chairs, bar counter, dining chairs, chair legs).
With the reference's alpha test on and off, the San Miguel canopy view's reference mean visibility is 0.669 / 0.547
(Bistro cafe corner 0.807 / 0.790), so cutouts are respected on both sides. Glass (`KHR_materials_transmission`) is drawn
by Donut's forward pass and is not in the G-buffer, so screen-space AO looks through it, and the RTAO reference skips
non-opaque materials too.

## Presets and batch runs

A **preset** is a JSON file holding everything that decides a frame: scene, camera, shared radius, techniques A/B with all
their options, split, debug view, AA mode and exposure, lighting switches, environment, lights, RTAO reference settings
and metrics ROI. AO Lab panel > **Presets & batch**: **Save preset...** writes the current state, **Load preset...** or
the `presets/` list applies one (loading its scene first if needed). Applying a preset recreates techniques A and B, so
they start from their defaults plus the preset's options and with empty history.

- Keys left out take their **default** values, not the current ones, so a preset gives the same image whatever was set
  before. Exceptions: without `"camera"` the camera stays where it is, and without `"lights"` the scene's lights are kept.
  A `"lights"` list is the complete set: added lights are replaced, scene lights are matched by type and name, and scene
  lights it does not list are switched off.
- `"base": "other.json"` starts from another preset (path relative to the file); the file's own keys are merged on top,
  and `null` removes a key (JSON merge patch).
- Paths (`scene`, `environment.hdr`) are relative to `media/` when the file is under it.
- `"camera"` is `{"position": [...], "target": [...]}` or `{"preset": n}` (the scene's camera preset n). A saved preset
  keeps the exact target it was given (e.g. by `-camera`) while the camera has not moved, so reloading it reproduces
  the view bit for bit.
- Technique options use the `-optA` keys; `techniqueA.id` is a technique name or id. Lighting keys are the `-lit` keys.
  `render.exposure` is a fixed adapted luminance or `"auto"`.

Minimal preset (`presets/analytic_base.json`):

```json
{
  "scene": "ao_test_analytic/ao_test_analytic.gltf",
  "camera": {"preset": 1},
  "radius": 0.5,
  "techniqueA": {"id": "xegtao", "options": {"temporalNoise": 0}},
  "render": {"antiAliasing": "none", "exposure": 0.05},
  "reference": {"enabled": true, "samples": 256}
}
```

A **batch plan** runs presets one after another and saves images, the state as captured and error metrics:

```json
{
  "output": "out/batch/analytic_compare",
  "outputs": ["lit", "visibility", "bentNormal", "diff", "bentError"],
  "warmupFrames": 60,
  "base": "../presets/analytic_base.json",
  "runs": [{"name": "bowl90", "camera": {"preset": 3}}, {"name": "sphere", "camera": {"preset": 5}}],
  "variants": [
    {"name": "xegtao_gt", "techniqueA": {"id": "xegtao", "options": {"preset": 1}}},
    {"name": "cortao_refcap", "techniqueA": {"id": "cortao", "options": {"refCap": 1}}}
  ]
}
```

- Every run is `base` + run + variant (merge patch); with `variants`, each run is combined with each variant. A run can
  also be just a preset file name. Relative files are looked up next to the batch file first.
- `outputs` are debug views by key: `lit`, `visibility`, `bentNormal`, `bentNormalAngle`, `coneAngle`, `diff`,
  `bentError`, `gbufferNormal`, `techniqueDebug`, `specularOcclusion`, `diffuseVisibility`, `microShadow` (or numbers as
  in `-view`). `diff` and `bentError` are skipped in runs without a reference. `format`: `png` (default) or `bmp`.
- A run is captured after `warmupFrames` frames, once textures have loaded, the reference has its samples and a
  progressive RTAO in slot A/B has converged. Each view takes one frame.
- File names: `<NNN>_<run name>_<technique>[-<options that differ from the defaults>]_r<radius>_<view>.png`, e.g.
  `003_bowl90_cortao_refcap_cortao-refCap1-temporalNoise0_r0.5_visibility.png`. Long option lists are shortened and get a
  hash. `<prefix>.json` next to the images is the state as captured (loadable as a preset).
- `metrics.csv` in the output folder gets one row per run and slot (A, and B in split mode) when a reference is enabled:
  bias, MAE, RMSE against the reference, bent normal error, GPU time, and the file prefix. It is recreated by each batch.
- `runs.csv` gets one row per run in every batch (name, technique, option tag, radius, size, GPU time, file prefix),
  with or without a reference.
- `"dumpFrames": N` writes the raw `AO_BentNormal` of slot A for N consecutive frames per run to
  `<prefix>_fNNN.aobn` (`"AOBN"`, uint32 width, uint32 height, then RGBA16F rows; reader in
  `tools/report_cortao_bias/aobn.py`). A 1080p frame is 16 MB.
- Run from the panel (**Run batch...**) or with `-batch <file>`, which exits when done. `batches/analytic_compare.json`
  (12 runs, about 15 s) and `batches/sponza_techniques.json` are examples.
- Locked exposure is now applied immediately instead of adapting over wall-clock time, so captures no longer depend on the
  frame count.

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
- Auto-reload and **Recompile** (Ctrl+R) compile `shaders/shaders.cfg`, which includes AO Lab's AO conversion shader. To update Donut's SSAO compute or blur shader in a running binary-shader build, run `cmake --build build --config Release --target donut-shader` for the active configuration, then click **Reload Shaders**. Static framework shaders require rebuilding and restarting the application.
- Debug builds compile shaders with `--embedPDB -O0` for source-level debugging in RenderDoc/PIX.
- The app keeps rendering while unfocused (so edits show up while the editor has focus); toggle in the AO Lab panel.

## Command line

| Option | Effect |
|---|---|
| `-vk` / `-dx12` | Graphics API (default DX12) |
| `-debug` | D3D12 debug layer / Vulkan validation + NVRHI validation |
| `-techA <t>`, `-techB <t>` | Technique id or name: 0 `none`, 1 `ssao` (Donut SSAO), 2 `xegtao`, 8 `rtao` (reference), 9 `fsao`, 10 `cortao` |
| `-optA key=value`, `-optB key=value` | Technique option. Donut SSAO: `amount`, `surfaceBias`, `powerExponent`, `backgroundViewDepth`, `directional` (0/1), `bentNormalK`. XeGTAO: `quality` (0-3), `denoisePasses` (0-3), `radiusMultiplier`, `falloffRange`, `sampleDistributionPower`, `thinOccluderCompensation`, `finalValuePower`, `depthMipSamplingOffset`, `depthMipSource` (0 XeGTAO, 1 farthest, 2 nearest), `sliceMode` (0 XeGTAO screen XY, 1 view-tangent uniform, 2 screen XY + Jacobian), `screenBounds` (0 clamp, 1 discard OOB), `powerAfterDenoise` (0/1), `fp32`, `temporalNoise`, `preset` (0 defaults, 1 ground truth), `bentWeight` (0 cosine, 1 uniform bent normal), `slices` (0 = quality level's), `debug` (1 reconstruction, 2 normals, 3 view normal, 4 depth MIP, 5 edges), `debugScale`, `debugMip`. None: `pack` (0, 1 = view-space z in `w`, 2 = N.V in `w`; for offline analysis of dumps). RTAO: `mode` (0 progressive, 1 matched), `raysPerFrame`, `maxSamples`, `seed`, `normalBias`, `tMin`, `alphaTest` (0/1), `frozen`, `bentWeight` (0 cosine, 1 uniform: one extra uniformly distributed ray per sample for the bent normal), plus denoiser keys (`spatialPasses`, `depthSigma`, `normalPower`, `temporal`, `temporalAlpha`, `temporalDepthThresh`, `temporalNormalThresh`, `clampHistory`, `motionVectors` (0/1: reproject moving pixels with the G-buffer motion vectors), `historyLength` (0/1: per-pixel history length, alpha = max(1/(n+1), temporalAlpha)), `dynamicHistoryCap` (history cap for moving pixels, default 4)). FSAO: `numPairs`, `numSteps`, `thickness`, `depthBias`, `normalBias`, `temporalNoise`, `stepJitter`, plus the same denoiser keys. CORTAO: `samples` (4/8/16/32), `rays` (8/16/32), `bentWeight` (0 upstream cosine, 1 uniform, 2 cosine centred), `lut` (0/1), `worldRadius` (0/1), `screenRatio`, `refCap` (0/1: screen-space cap 1.0 for reference comparisons), `mipBias`, `maxSlope`, `backfaceThreshold`, `backfaceBoost`, `filter` (0 off, 1 small, 2 large), `filterDepth`, `filterNormal`, `temporalNoise`, `debug` (1 reconstruction, 2 projection, 3 packed normal, 4 view normal, 5 packed depth MIP), `debugScale`, `debugMip`, plus the same denoiser keys |
| `-split` | A/B split screen |
| `-view <n>` | Debug view: 0 lit, 1 visibility, 2 bent normal, 3 bent-vs-N angle, 4 visible cone half-angle, 5 visibility - reference, 6 bent normal error vs reference, 7 G-buffer normal, 8 technique debug output, 9 lighting: specular occlusion, 10 lighting: diffuse visibility, 11 lighting: direct light kept |
| `-radius <m>` | Shared world-space AO radius |
| `-noTaa` | Disable TAA (no camera jitter, for exact reference comparisons) |
| `-refSamples <n>`, `-refRaysPerFrame <n>`, `-refSeed <s>`, `-refBias <m>`, `-refAlphaTest <0/1>` | Enable dedicated Progressive RTAO reference pass (auto-pauses TAA jitter by default; unlocks views 5/6 and error metrics) |
| `-roi x0 y0 x1 y1` | Normalized `[0, 1]` screen ROI for error metrics |
| `-metricsCsv <file.csv>` | Append error metrics + GPU timings to CSV and exit when auto-capture finishes |
| `-camera px py pz tx ty tz` | First-person camera at p looking at t |
| `-camPreset <1..N>` | Jump to a numbered camera preset on load (runtime hotkeys: `1`–`6` to jump, `Shift+1`–`6` to save current view) |
| `-screenshot <file.bmp>` | Save the frame (no UI) after `-screenshotFrames <n>` frames (default 120) or `-screenshotTime <s>` seconds, then exit |
| `-screenshotUI` | Include the ImGui windows in the auto-screenshot |
| `-screenshotCount <n>` | Save `n` consecutive frames as `<stem>_000<ext>`, `<stem>_001<ext>`, ... (the log records frame, animation time and camera position of each) |
| `-anim`, `-animTime <s>` | Start with scene animations on; animation clock at scene load |
| `-fixedDt <s>` | Fixed time step for animations and camera motion (deterministic sequences; `0` freezes the animation at `-animTime`) |
| `-cameraVel vx vy vz` | Move the first-person camera at a constant velocity (m/s), keeping its direction |
| `-motionStartFrame <n>` | Animations and `-cameraVel` start after `n` frames since load, so temporal history converges on a static frame first |
| `-noShaderWatch` | Start with the shader file watcher off (Ctrl+R still works) |
| `-log <file>` | Write log messages to a file (no message boxes) |
| `-env <file>`, `-envRotation <deg>`, `-envIntensity <x>`, `-noEnvIbl` | Environment IBL: HDR/EXR source, rotation, intensity; or off |
| `-sunIrradiance <x>` | Sun irradiance (0 = off, e.g. to look at IBL or local lights only) |
| `-lit key=value` | Lighting switches: `bentDiffuse` (0..1), `so` (0 none, 1 multiply, 2 Lagarde, 3 cone), `specCone` (0 simple, 1 GGX), `multiBounce` (0 none, 1 Jimenez, 2 geometric), `energy`, `microShadow`, `microSoftness` (deg), `microStrength`, `roughness`, `metalness` (< 0 = no override) |
| `-fixedExposure <lum>` | Lock the adapted luminance (auto-exposure off, applied immediately) for brightness comparisons |
| `-preset <file.json>` | Apply an experiment preset at startup (its scene is loaded instead of the default; the preset wins over other options) |
| `-savePreset <file.json>` | Save the state as a preset when the auto-capture point is reached (`-screenshotFrames` / `-screenshotTime`), then exit; turns command-line options into a preset |
| `-batch <file.json>` | Run a batch plan, then exit |
| `-pointLight x y z r g b intensity` | Add a point light (repeatable) |
| `-spotLight x y z dx dy dz intensity inner outer` | Add a white spot light; angles in degrees (repeatable) |

Donut SSAO (`SsaoPass`) is an HBAO+ / SAO-style obscurance estimator, not Crytek-style or normal-oriented hemisphere-kernel SSAO. It reconstructs surface points from a 16-tap spiral disc on deinterleaved quarter-resolution depth and weights each sample by `saturate(N·V - bias) * (1 - |V|²/R²)`. Its output is an empirical obscurance scaled by `amount`, not cosine-weighted visibility. Its directional mode accumulates occluder directions (an SH band-1 term), not unoccluded directions.

Examples (interior Sponza). Donut SSAO directional occlusion vs scalar, bent-normal angle view:

```powershell
bin\ao_lab.exe -camera 9 1.6 -1.2 -4 3.5 1.5 -view 3 -split -optA directional=1 -techB 1
```

XeGTAO vs Donut SSAO, visibility:

```powershell
bin\ao_lab.exe -camera 9 1.6 -1.2 -4 3.5 1.5 -view 1 -split -techA 2 -techB 1
```

## Licenses

GLab's own code is licensed under the [GNU General Public License v3.0](LICENSE).

Third-party code and assets keep their original licenses and headers:
- Donut / Donut-Samples: MIT (code copied from Donut keeps its original header).
- XeGTAO (`shaders/xegtao/`): MIT (Intel).
- CORTAO (`shaders/cortao/`, `media/cortao/`): MIT (Fenris Creations); GLab's changes are marked `// GLab:` in the files.
- Fonts (`media/fonts/`): Apache-2.0.
- Note: NVIDIA RTXPT code (if used in later stages) is under the NVIDIA RTX SDKs License, which is incompatible with GPLv3.

<p align="center">
  <img src="gemi.png" alt="Gemini" />
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="cc.png" alt="Claude" />
</p>


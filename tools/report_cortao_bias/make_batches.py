"""Batch plans for docs/cortao_bias_perf_report.md (CORTAO bias / bent normal noise / cost vs GTAO and RTAO, 2026-12).

Writes batches/report_cortao_bias/*.json. Run with tools/report_cortao_bias/run_all.py.

data_<scene>   8 game views. Per view: G-buffer dumps, 1024 spp RTAO references (cosine and uniform bent normal) and
               32 consecutive raw AO_BentNormal frames ("dumpFrames") of every configuration, temporal noise on, TAA off.
               Everything is analysed offline from the raw dumps (analyze.py).
rays_<scene>   the same 32-frame dumps for CORTAO with 32 rays instead of 16 (the bent normal is built from the ray
               bits, so the ray count - not the sample count - sets its resolution). Uses the references of data_<scene>.
raw_bistro     one view (dining_room) with the built-in spatial filters off: what the estimators produce before filtering.
perf_<scene>   GPU time only (no dumps, long warm-up), run at 1080p / 1440p / 2160p.

GTAO = XeGTAO with the project's choice of a uniform-weighted bent normal (visibility stays cosine-weighted).
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "batches", "report_cortao_bias")

# scene: (base preset, [(camera preset, run name)])
SCENES = {
    "sponza": ("../../presets/sponza_overview.json", [(4, "side_arcade"), (6, "grazing_floor")]),
    "bistro": ("../../presets/bistro_base.json", [(3, "long_street"), (4, "dining_room"), (5, "bar_counter")]),
    "san_miguel": ("../../presets/san_miguel_base.json", [(2, "dining_trees"), (4, "canopy"), (5, "grazing_legs")]),
}
PERF_VIEWS = {"sponza": [4], "bistro": [4], "san_miguel": [2]}

REF_SPP = 1024


def variant(name, tech, **options):
    options.setdefault("temporalNoise", None if tech in ("none", "rtao") else 1)
    return {"name": name, "techniqueA": {"id": tech, "options": options}}


def rtao_ref(name, uniform, seed=0):
    return variant(name, "rtao", mode=0, maxSamples=REF_SPP, raysPerFrame=32, alphaTest=1, bentWeight=int(uniform), seed=seed)


# XeGTAO entry points fix the step count: quality 1 = 2 steps, 2 / 3 = 3 steps; "slices" overrides the slice count.
def gtao(name, slices, steps, **options):
    quality = {(2, 2): 1, (3, 3): 2, (9, 3): 3}.get((slices, steps))
    if quality is None:
        quality = 1 if steps == 2 else 2
        options["slices"] = slices
    return variant(name, "xegtao", quality=quality, **options)


CONFIGS = [
    # GTAO, uniform bent normal (the project's configuration), slices x steps
    gtao("g22u", 2, 2, bentWeight=1),
    gtao("g32u", 3, 2, bentWeight=1),
    gtao("g33u", 3, 3, bentWeight=1),
    gtao("g63u", 6, 3, bentWeight=1),
    gtao("g93u", 9, 3, bentWeight=1),
    gtao("g33u_vt", 3, 3, bentWeight=1, sliceMode=1),     # slices uniform in the plane perpendicular to V
    gtao("g33c", 3, 3),                                    # XeGTAO as shipped: cosine bent normal
    # CORTAO, samples (16 rays, LUTs, large filter, world radius with the 0.2 screen-height cap)
    variant("c8u", "cortao", samples=8, bentWeight=1),
    variant("c16u", "cortao", bentWeight=1),
    variant("c32u", "cortao", samples=32, bentWeight=1),
    variant("c16c", "cortao"),                             # upstream: cosine bent normal
    variant("c16cc", "cortao", bentWeight=2),              # cosine, "hemisphere - occluded" form
    variant("c16u_cap1", "cortao", bentWeight=1, refCap=1),  # reference only: screen cap 1.0
    # RTAO at a real-time budget: 1 sample per pixel and frame (+ 1 uniform ray for the bent normal)
    variant("rt1u_raw", "rtao", mode=1, raysPerFrame=1, bentWeight=1, spatialPasses=0, temporal=0, temporalNoise=None),
    variant("rt1u", "rtao", mode=1, raysPerFrame=1, bentWeight=1, spatialPasses=1, temporal=1, temporalNoise=None),
]

# CORTAO ray count: 16 samples, 32 rays (no bent normal LUT at 32 rays: analytic path)
RAY_CONFIGS = [
    variant("c16u_r32", "cortao", bentWeight=1, rays=32),
    variant("c16c_r32", "cortao", rays=32),
]

# Built-in spatial filters off (CORTAO filter pass / XeGTAO denoise), one view
RAW_CONFIGS = [
    gtao("g33u_dn0", 3, 3, bentWeight=1, denoisePasses=0),
    gtao("g33c_dn0", 3, 3, denoisePasses=0),
    variant("c16u_nofilter", "cortao", bentWeight=1, filter=0),
    variant("c16c_nofilter", "cortao", filter=0),
    variant("c32u_nofilter", "cortao", samples=32, bentWeight=1, filter=0),
    variant("c16u_r32_nofilter", "cortao", bentWeight=1, rays=32, filter=0),
]
RAW_VIEWS = {"bistro": [4]}

DATA_VARIANTS = [
    variant("gbuf_z", "none", pack=1),
    variant("gbuf_nv", "none", pack=2),
    rtao_ref("ref_cos", False),
    rtao_ref("ref_uni", True),
    rtao_ref("ref_uni_seed1", True, seed=1),   # reference noise floor: angle between two independent references
] + CONFIGS

PERF_VARIANTS = CONFIGS + [
    variant("rt1c_raw", "rtao", mode=1, raysPerFrame=1, bentWeight=0, spatialPasses=0, temporal=0, temporalNoise=None),
    RAW_CONFIGS[2],
    RAY_CONFIGS[0],
    RAW_CONFIGS[0],
]


def camera(preset, scene):
    # sponza_overview.json sets an explicit position / target; remove them so the camera preset applies
    if scene == "sponza":
        return {"position": None, "target": None, "preset": preset}
    return {"preset": preset}


def write(name, plan):
    path = os.path.join(OUT_DIR, name + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=1)
    print("wrote", os.path.relpath(path, ROOT), len(plan["runs"]) * len(plan["variants"]), "runs")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for scene, (base, views) in SCENES.items():
        runs = [{"name": name, "camera": camera(preset, scene), "reference": {"enabled": False}} for preset, name in views]
        write("data_" + scene, {
            "output": "out/bias_report/data_" + scene,
            "outputs": ["visibility", "bentNormal"],
            "warmupFrames": 60,
            "dumpFrames": 32,
            "metrics": False,
            "base": base,
            "runs": runs,
            "variants": DATA_VARIANTS,
        })
        write("rays_" + scene, {
            "output": "out/bias_report/rays_" + scene,
            "outputs": ["visibility", "bentNormal"],
            "warmupFrames": 60,
            "dumpFrames": 32,
            "metrics": False,
            "base": base,
            "runs": runs,
            "variants": RAY_CONFIGS,
        })
        if scene in RAW_VIEWS:
            write("raw_" + scene, {
                "output": "out/bias_report/raw_" + scene,
                "outputs": ["visibility", "bentNormal"],
                "warmupFrames": 60,
                "dumpFrames": 32,
                "metrics": False,
                "base": base,
                "runs": [r for r, (preset, _) in zip(runs, views) if preset in RAW_VIEWS[scene]],
                "variants": RAW_CONFIGS,
            })
        perf_runs = [r for r, (preset, _) in zip(runs, views) if preset in PERF_VIEWS[scene]]
        write("perf_" + scene, {
            "output": "out/bias_report/perf_" + scene,   # run_all.py appends _<height>
            "outputs": ["visibility"],
            "warmupFrames": 300,
            "metrics": False,
            "base": base,
            "runs": perf_runs,
            "variants": PERF_VARIANTS,
        })


if __name__ == "__main__":
    main()

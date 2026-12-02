"""Generate the batch plans for docs/cortao_vs_xegtao_report.md (CORTAO vs XeGTAO survey, 2026-12).

Writes batches/report_cortao_gtao/*.json. Run each with
    bin\\ao_lab.exe -batch batches\\report_cortao_gtao\\<name>.json
Outputs go to out/report/<name>/ (images, metrics.csv).

E1 (accuracy_<scene>): every camera preset of every scene against a 256 spp RTAO reference with
    XeGTAO defaults, XeGTAO ground-truth preset, CORTAO defaults, CORTAO with the reference cap, and the
    progressive RTAO itself in slot A (so its visibility image can be used for custom error maps).
E2 (sweep_<scene>): one option at a time around the defaults, on a few representative views.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "batches", "report_cortao_gtao")

SCENES = {
    # name: (base preset, camera presets used in E1, run names, camera presets used in E2)
    "analytic": ("../../presets/analytic_base.json",
                 [2, 3, 4, 5, 6, 7, 8, 9],
                 ["bowl120", "bowl90", "bowl60", "sphere", "disk", "groove60", "groove90", "groove120"],
                 [3, 5, 6, 8]),
    "sponza": ("../../presets/sponza_overview.json",
               [1, 2, 3, 4, 5, 6],
               ["courtyard", "foliage_chain", "upper_vaults", "side_arcade", "lion", "grazing_floor"],
               [1, 2, 4]),
    "bistro": ("../../presets/bistro_base.json",
               [1, 2, 3, 4, 5, 6],
               ["cafe_corner", "elevated_street", "long_street", "dining_room", "bar_counter", "door_to_terrace"],
               [1, 4, 5]),
    "san_miguel": ("../../presets/san_miguel_base.json",
                   [1, 2, 3, 4, 5, 6],
                   ["courtyard", "dining_trees", "table_closeup", "canopy", "grazing_legs", "vine_arch"],
                   [2, 3, 5]),
}

RTAO_REF = {"name": "rtao_ref", "techniqueA": {"id": "rtao", "options": {
    "mode": 0, "maxSamples": 256, "raysPerFrame": 8, "alphaTest": 1, "temporalNoise": None}}}

E1_VARIANTS = [
    {"name": "xegtao", "techniqueA": {"id": "xegtao"}},
    {"name": "xegtao_gt", "techniqueA": {"id": "xegtao", "options": {"preset": 1}}},
    {"name": "cortao", "techniqueA": {"id": "cortao"}},
    {"name": "cortao_refcap", "techniqueA": {"id": "cortao", "options": {"refCap": 1}}},
    RTAO_REF,
]


def xe(name, **opts):
    return {"name": "xe_" + name, "techniqueA": {"id": "xegtao", "options": opts}}


def co(name, **opts):
    return {"name": "co_" + name, "techniqueA": {"id": "cortao", "options": opts}}


E2_VARIANTS = [
    xe("default"),
    # XeGTAO quality / denoise
    xe("q0", quality=0), xe("q1", quality=1), xe("q3", quality=3),
    xe("dn0", denoisePasses=0), xe("dn2", denoisePasses=2), xe("dn3", denoisePasses=3),
    # XeGTAO heuristics
    xe("gt", preset=1),
    xe("rm1", radiusMultiplier=1.0),
    xe("fp1", finalValuePower=1.0),
    xe("fr01", falloffRange=0.1),
    xe("thin03", thinOccluderCompensation=0.3), xe("thin07", thinOccluderCompensation=0.7),
    xe("sdp1", sampleDistributionPower=1.0),
    xe("mipfar", depthMipSource=1), xe("mipnear", depthMipSource=2),
    xe("slice_vt", sliceMode=1), xe("slice_jac", sliceMode=2),
    xe("discard", screenBounds=1),
    xe("fp32", fp32=1),
    co("default"),
    # CORTAO sample / ray counts
    co("s4", samples=4), co("s8", samples=8), co("s32", samples=32),
    co("r8", rays=8), co("r32", rays=32),
    co("s8r8", samples=8, rays=8),
    co("nolut", lut=0),
    # CORTAO filters
    co("filt0", filter=0), co("filt1", filter=1),
    co("st", spatialPasses=1, temporal=1),
    # CORTAO radius handling
    co("cap01", screenRatio=0.1), co("cap05", screenRatio=0.5), co("refcap", refCap=1),
    co("screenonly", worldRadius=0),
    # CORTAO heuristics
    co("bfb0", backfaceBoost=0.0), co("bfb1", backfaceBoost=1.0),
    co("bft_m1", backfaceThreshold=-1.0), co("bft1", backfaceThreshold=1.0),
    co("slope1", maxSlope=1.0), co("slope16", maxSlope=16.0),
    co("mip_m8", mipBias=-8.0), co("mip_m2", mipBias=-2.0), co("mip0", mipBias=0.0),
]


def camera(preset, scene):
    # sponza_overview.json sets an explicit position / target; remove them so the preset applies
    if scene == "sponza":
        return {"position": None, "target": None, "preset": preset}
    return {"preset": preset}


def write(name, plan):
    path = os.path.join(OUT_DIR, name + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)
    print("wrote", os.path.relpath(path, ROOT), len(plan["runs"]) * len(plan["variants"]), "runs")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for scene, (base, presets, names, sweep_presets) in SCENES.items():
        runs = [{"name": n, "camera": camera(p, scene)} for p, n in zip(presets, names)]
        write("accuracy_" + scene, {
            "output": "out/report/accuracy_" + scene,
            "outputs": ["lit", "visibility", "bentNormal", "diff"],
            "warmupFrames": 60,
            "base": base,
            "runs": runs,
            "variants": E1_VARIANTS,
        })
        sweep_runs = [r for r, p in zip(runs, presets) if p in sweep_presets]
        write("sweep_" + scene, {
            "output": "out/report/sweep_" + scene,
            "outputs": ["visibility"],
            "warmupFrames": 30,
            "base": base,
            "runs": sweep_runs,
            "variants": E2_VARIANTS,
        })


if __name__ == "__main__":
    main()

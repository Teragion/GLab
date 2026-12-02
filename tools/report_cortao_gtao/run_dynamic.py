"""Temporal / dynamic experiments for docs/cortao_vs_xegtao_report.md.

    python tools/report_cortao_gtao/run_dynamic.py [flicker] [robot] [strafe] [distance] [converged]

Each experiment launches bin/ao_lab.exe once per configuration with the deterministic-motion switches
(-fixedDt, -anim, -animTime, -motionStartFrame, -cameraVel, -screenshotCount). Outputs: out/report/dyn/<experiment>/.

flicker   static camera and scene, game settings (temporal noise on). 32 consecutive frames of the raw AO buffer
          (TAA off, view 1) and of the lit image (TAA on), per configuration and scene.
robot     sponza-plus.scene.json (two animated BrainStem robots). History converges on a frozen pose, then the robot
          dances at 60 fps; 8 frames are captured 30 frames after motion starts. Each captured pose is re-rendered
          frozen (converged history) as the target the moving frame should match.
strafe    Sponza side arcade, camera strafes sideways at 2 m/s (static scene). Moving frames vs frozen camera at the
          same position.
distance  Analytic sphere-on-floor tile seen from 0.46 m to 4 m (same direction); single frames vs progressive RTAO.
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXE = os.path.join(ROOT, "bin", "ao_lab.exe")
OUT = os.path.join(ROOT, "out", "report", "dyn")
DT = 1.0 / 60.0

SCENES = {
    "sponza": ["media/glTF-Sample-Assets/Models/Sponza/glTF/Sponza.gltf", "-camPreset", "1"],
    "bistro": ["media/bistro/bistro/bistro.gltf", "-camPreset", "4"],
    "san_miguel": ["media/san_miguel/san_miguel.gltf", "-camPreset", "2"],
}

CONFIGS = {
    "none": ["-techA", "none"],
    "xegtao": ["-techA", "xegtao"],
    "xegtao_dn0": ["-techA", "xegtao", "-optA", "denoisePasses=0"],
    "xegtao_dn3": ["-techA", "xegtao", "-optA", "denoisePasses=3"],
    "cortao": ["-techA", "cortao"],
    "cortao_filt0": ["-techA", "cortao", "-optA", "filter=0"],
    "cortao_filt1": ["-techA", "cortao", "-optA", "filter=1"],
    "cortao_s8r8": ["-techA", "cortao", "-optA", "samples=8", "-optA", "rays=8"],
    "cortao_st": ["-techA", "cortao", "-optA", "spatialPasses=1", "-optA", "temporal=1"],
    # shared temporal filter variants (2026-12-03): temporal only, motion vectors, history length
    "cortao_tonly": ["-techA", "cortao", "-optA", "spatialPasses=0", "-optA", "temporal=1"],
    "cortao_st_mv": ["-techA", "cortao", "-optA", "spatialPasses=1", "-optA", "temporal=1", "-optA", "motionVectors=1"],
    "cortao_st_mvhl": ["-techA", "cortao", "-optA", "spatialPasses=1", "-optA", "temporal=1", "-optA", "motionVectors=1",
                       "-optA", "historyLength=1"],
    "cortao_tonly_mv": ["-techA", "cortao", "-optA", "spatialPasses=0", "-optA", "temporal=1", "-optA", "motionVectors=1"],
    "cortao_tonly_mvhl": ["-techA", "cortao", "-optA", "spatialPasses=0", "-optA", "temporal=1", "-optA", "motionVectors=1",
                          "-optA", "historyLength=1"],
    "rtao_ref": ["-techA", "rtao", "-optA", "mode=0", "-optA", "maxSamples=256", "-optA", "raysPerFrame=16"],
}


def run(args, log, check_log=True):
    cmd = [EXE, "-noShaderWatch", "-radius", "0.5", "-log", log] + args
    print(" ".join(os.path.relpath(c, ROOT) if os.path.isabs(c) else c for c in cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    with open(log, encoding="utf-8", errors="replace") as f:
        text = f.read()
    bad = [l for l in text.splitlines() if l.strip() and not l.startswith("[info]")]
    if check_log and bad:
        print("  log:", *bad[:5], sep="\n    ")
    return text


SHOT_RE = re.compile(r"Auto screenshot '([^']+)': frame (\d+) since load, animation time ([0-9.\-]+) s"
                     r"(?:, camera ([-0-9.e]+) ([-0-9.e]+) ([-0-9.e]+))?")


def shots(text):
    return [(m.group(1), int(m.group(2)), float(m.group(3)),
             tuple(float(m.group(i)) for i in (4, 5, 6)) if m.group(4) else None) for m in SHOT_RE.finditer(text)]


def flicker():
    out = os.path.join(OUT, "flicker")
    os.makedirs(out, exist_ok=True)
    names = ["xegtao", "xegtao_dn0", "xegtao_dn3", "cortao", "cortao_filt0", "cortao_filt1", "cortao_s8r8", "cortao_st"]
    for scene, scene_args in SCENES.items():
        for name in names + ["rtao_ref"]:
            stem = os.path.join(out, f"{scene}_{name}")
            # raw AO buffer, no TAA: the per-frame noise the TAA has to remove
            run(scene_args + CONFIGS[name] + ["-noTaa", "-view", "1", "-screenshotFrames", "90",
                "-screenshotCount", "1" if name == "rtao_ref" else "32", "-screenshot", stem + "_vis.png"], stem + "_vis.log")
            if name == "rtao_ref":
                continue
            # what the player sees: lit, TAA on
            run(scene_args + CONFIGS[name] + ["-view", "0", "-fixedExposure", "0.05", "-screenshotFrames", "120",
                "-screenshotCount", "32", "-screenshot", stem + "_lit.png"], stem + "_lit.log")


ROBOT_SCENE = ["media/sponza-plus.scene.json", "-camera", "7.5", "1.4", "0.3", "4", "0.9", "-0.5", "-fixedExposure", "0.05"]


MV_CONFIGS = ["cortao", "cortao_st", "cortao_st_mv", "cortao_st_mvhl", "cortao_tonly", "cortao_tonly_mv", "cortao_tonly_mvhl"]


def robot(names=("none", "xegtao", "cortao", "cortao_st", "cortao_filt0"), sub="robot"):
    out = os.path.join(OUT, sub)
    os.makedirs(out, exist_ok=True)
    for name in names:
        for view, tag in (("0", "lit"), ("1", "vis")):
            stem = os.path.join(out, f"{name}_{tag}")
            text = run(ROBOT_SCENE + CONFIGS[name] + ["-view", view, "-anim", "-animTime", "1.0", "-fixedDt", repr(DT),
                       "-motionStartFrame", "90", "-screenshotFrames", "120", "-screenshotCount", "8",
                       "-screenshot", stem + "_move.png"], stem + "_move.log")
            for path, frame, t, _ in shots(text)[::4]:   # frozen targets for captures 0 and 4
                idx = os.path.splitext(path)[0][-3:]
                fstem = os.path.join(out, f"{name}_{tag}_frozen_{idx}")
                run(ROBOT_SCENE + CONFIGS[name] + ["-view", view, "-anim", "-animTime", f"{t:.6f}", "-fixedDt", "0",
                    "-screenshotFrames", "120", "-screenshot", fstem + ".png"], fstem + ".log")


STRAFE_SCENE = ["media/glTF-Sample-Assets/Models/Sponza/glTF/Sponza.gltf", "-fixedExposure", "0.05"]
STRAFE_START = (8.5, 1.5, -4.6)
STRAFE_TARGET = (1.0, 1.4, -3.9)
STRAFE_VEL = (0.0, 0.0, 2.0)


def strafe(names=("none", "xegtao", "cortao", "cortao_st", "cortao_filt0"), sub="strafe"):
    out = os.path.join(OUT, sub)
    os.makedirs(out, exist_ok=True)
    for name in names:
        for view, tag in (("0", "lit"), ("1", "vis")):
            stem = os.path.join(out, f"{name}_{tag}")
            cam = ["-camera", *map(str, STRAFE_START), *map(str, STRAFE_TARGET)]
            text = run(STRAFE_SCENE + cam + CONFIGS[name] + ["-view", view, "-fixedDt", repr(DT),
                       "-cameraVel", *map(str, STRAFE_VEL), "-motionStartFrame", "90", "-screenshotFrames", "120",
                       "-screenshotCount", "8", "-screenshot", stem + "_move.png"], stem + "_move.log")
            for path, frame, t, campos in shots(text)[::4]:
                idx = os.path.splitext(path)[0][-3:]
                d = tuple(campos[i] - STRAFE_START[i] for i in range(3))
                target = tuple(STRAFE_TARGET[i] + d[i] for i in range(3))
                fstem = os.path.join(out, f"{name}_{tag}_frozen_{idx}")
                run(STRAFE_SCENE + ["-camera", *(f"{c:.6f}" for c in campos), *(f"{c:.6f}" for c in target)]
                    + CONFIGS[name] + ["-view", view, "-screenshotFrames", "120", "-screenshot", fstem + ".png"], fstem + ".log")


DIST_SCENE = ["media/ao_test_analytic/ao_test_analytic.gltf", "-noTaa", "-view", "1"]
SPHERE_TARGET = (12.0, 0.05, 0.0)
SPHERE_DIR = (0.35, 0.95, 0.85)   # preset 5: position - target
DIST_SCALES = [0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def distance():
    out = os.path.join(OUT, "distance")
    os.makedirs(out, exist_ok=True)
    configs = {
        "xegtao": ["-techA", "xegtao", "-optA", "temporalNoise=0"],
        "xegtao_gt": ["-techA", "xegtao", "-optA", "temporalNoise=0", "-optA", "preset=1"],
        "cortao": ["-techA", "cortao", "-optA", "temporalNoise=0"],
        "cortao_refcap": ["-techA", "cortao", "-optA", "temporalNoise=0", "-optA", "refCap=1"],
        "rtao_ref": CONFIGS["rtao_ref"],
    }
    for s in DIST_SCALES:
        pos = tuple(SPHERE_TARGET[i] + SPHERE_DIR[i] * s for i in range(3))
        for name, args in configs.items():
            stem = os.path.join(out, f"s{s:.2f}_{name}")
            run(DIST_SCENE + ["-camera", *(f"{c:.4f}" for c in pos), *map(str, SPHERE_TARGET)] + args
                + ["-screenshotFrames", "60", "-screenshot", stem + ".png"], stem + ".log")


CONVERGED_SCENES = {
    "sponza": "media/glTF-Sample-Assets/Models/Sponza/glTF/Sponza.gltf",
    "bistro": "media/bistro/bistro/bistro.gltf",
    "san_miguel": "media/san_miguel/san_miguel.gltf",
}


def converged():
    """Every camera preset of the real scenes: 32 frames of the raw AO buffer with temporal noise (TAA off). Their mean
    is what a static camera converges to under TAA; compared with the E1 reference images by analyze_dynamic.py."""
    out = os.path.join(OUT, "converged")
    os.makedirs(out, exist_ok=True)
    for scene, path in CONVERGED_SCENES.items():
        for preset in range(1, 7):
            for name in ("xegtao", "cortao"):
                stem = os.path.join(out, f"{scene}_p{preset}_{name}")
                run([path, "-camPreset", str(preset)] + CONFIGS[name] + ["-noTaa", "-view", "1", "-screenshotFrames", "60",
                    "-screenshotCount", "32", "-screenshot", stem + ".png"], stem + ".log")


def robot_mv():
    robot(MV_CONFIGS, "robot_mv")


def strafe_mv():
    strafe(MV_CONFIGS, "strafe_mv")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["flicker", "robot", "strafe", "distance", "converged"]
    for t in todo:
        globals()[t]()

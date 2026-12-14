"""Runs the batches of docs/cortao_bias_perf_report.md.

    python tools/report_cortao_bias/run_all.py [data] [rays] [raw] [perf]

data: out/bias_report/data_<scene>/ (raw dumps, about 9 GB per view; delete them after analyze.py has run).
rays: out/bias_report/rays_<scene>/ (CORTAO 32-ray dumps, about 1 GB per view).
raw:  out/bias_report/raw_bistro/ (one view without the built-in spatial filters).
perf: out/bias_report/perf<pass>_<scene>_<height>/runs.csv at 1920x1080, 2560x1440 and 3840x2160, PERF_PASSES times
      (figures.py takes the median of the passes, then the median of the scenes; the passes are 0.1 - 3 ms).
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXE = os.path.join(ROOT, "bin", "ao_lab.exe")
BATCHES = os.path.join(ROOT, "batches", "report_cortao_bias")
OUT = os.path.join(ROOT, "out", "bias_report")
SCENES = ["sponza", "bistro", "san_miguel"]
RESOLUTIONS = [(1920, 1080), (2560, 1440), (3840, 2160)]
PERF_PASSES = 2


def run(batch, log, extra=()):
    cmd = [EXE, "-noShaderWatch", "-batch", batch, "-log", log, *extra]
    print(" ".join(os.path.relpath(c, ROOT) if os.path.isabs(c) else c for c in cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    with open(log, encoding="utf-8", errors="replace") as f:
        bad = [l for l in f.read().splitlines() if l.strip() and not l.startswith("[info]")]
    if bad:
        print("  log:", *bad[:8], sep="\n    ")


def data():
    for scene in SCENES:
        run(os.path.join(BATCHES, f"data_{scene}.json"), os.path.join(OUT, f"data_{scene}.log"))


def rays():
    for scene in SCENES:
        run(os.path.join(BATCHES, f"rays_{scene}.json"), os.path.join(OUT, f"rays_{scene}.log"))


def raw():
    run(os.path.join(BATCHES, "raw_bistro.json"), os.path.join(OUT, "raw_bistro.log"))


def perf():
    for i in range(PERF_PASSES):
        for scene in SCENES:
            with open(os.path.join(BATCHES, f"perf_{scene}.json"), encoding="utf-8") as f:
                plan = json.load(f)
            for width, height in RESOLUTIONS:
                tag = f"perf{i}_{scene}_{height}"
                plan_res = dict(plan, output=f"out/bias_report/{tag}",
                                base=os.path.join(ROOT, "presets", os.path.basename(plan["base"])))
                plan_path = os.path.join(OUT, f"_{tag}.json")   # the resolution is a command-line switch
                with open(plan_path, "w", encoding="utf-8") as f:
                    json.dump(plan_res, f)
                try:
                    run(plan_path, os.path.join(OUT, f"{tag}.log"), ["-width", str(width), "-height", str(height)])
                finally:
                    os.unlink(plan_path)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for t in sys.argv[1:] or ["data", "rays", "raw", "perf"]:
        globals()[t]()

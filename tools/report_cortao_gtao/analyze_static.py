"""Static analysis for docs/cortao_vs_xegtao_report.md: accuracy tables (E1), screen-edge error, option sweeps (E2).

    python tools/report_cortao_gtao/analyze_static.py

Prints Markdown tables to stdout and writes out/report/static_summary.md.
"""
import io
import os
import statistics
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, read_metrics, image_of, load_v  # noqa: E402

SCENES = ["analytic", "sponza", "bistro", "san_miguel"]
E1_TECHS = ["xegtao", "xegtao_gt", "cortao", "cortao_refcap"]
TECH_LABEL = {"xegtao": "XeGTAO", "xegtao_gt": "XeGTAO GT", "cortao": "CORTAO", "cortao_refcap": "CORTAO refCap"}

out = io.StringIO()


def p(*a):
    print(*a)
    print(*a, file=out)


def views_of(rows):
    seen = []
    for name in rows:
        if name.endswith("_rtao_ref"):
            seen.append(name[: -len("_rtao_ref")])
    return seen


def accuracy_tables():
    p("## E1 accuracy (single frame, temporal noise off, TAA off, 256 spp RTAO reference, R = 0.5 m)\n")
    agg = {t: [] for t in E1_TECHS}
    for scene in SCENES:
        rows = read_metrics("accuracy_" + scene)
        p(f"### {scene}\n")
        p("| view | " + " | ".join(f"{TECH_LABEL[t]} bias / MAE / bent°" for t in E1_TECHS) + " | mean V ref |")
        p("|---|" + "---|" * (len(E1_TECHS) + 1))
        for v in views_of(rows):
            cells = []
            for t in E1_TECHS:
                r = rows[f"{v}_{t}"]
                cells.append(f"{r['v_bias']:+.3f} / {r['v_mae']:.3f} / {r['bent_angle_deg']:.1f}")
                agg[t].append((scene, r))
            p(f"| {v} | " + " | ".join(cells) + f" | {rows[f'{v}_rtao_ref']['mean_v_ref']:.3f} |")
        p("")
    p("### mean over views\n")
    p("| technique | scenes | bias | MAE | RMSE | bent° | GPU ms (median) |")
    p("|---|---|---|---|---|---|---|")
    for group, scenes in (("analytic", ["analytic"]), ("real scenes", ["sponza", "bistro", "san_miguel"])):
        for t in E1_TECHS:
            rs = [r for s, r in agg[t] if s in scenes]
            p(f"| {TECH_LABEL[t]} | {group} | {np.mean([r['v_bias'] for r in rs]):+.3f} | {np.mean([r['v_mae'] for r in rs]):.3f} | "
              f"{np.mean([r['v_rmse'] for r in rs]):.3f} | {np.mean([r['bent_angle_deg'] for r in rs]):.1f} | "
              f"{statistics.median([r['gpu_ms'] for r in rs]):.3f} |")
    p("")


BANDS = [(0, 16), (16, 48), (48, 96), (96, 192), (192, 10000)]


def edge_analysis():
    """Error as a function of the distance to the nearest screen edge (real scenes only)."""
    p("## Screen-edge error (real scenes, all views): MAE / bias by distance to the nearest screen edge\n")
    acc = {t: [[0.0, 0.0, 0] for _ in BANDS] for t in E1_TECHS}
    dist = None
    for scene in ["sponza", "bistro", "san_miguel"]:
        rows = read_metrics("accuracy_" + scene)
        for v in views_of(rows):
            ref = load_v(image_of(rows[f"{v}_rtao_ref"]))
            if dist is None:
                h, w = ref.shape
                yy, xx = np.mgrid[0:h, 0:w]
                dist = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy))
            for t in E1_TECHS:
                d = load_v(image_of(rows[f"{v}_{t}"])) - ref
                for i, (a, b) in enumerate(BANDS):
                    m = (dist >= a) & (dist < b)
                    acc[t][i][0] += float(np.abs(d[m]).sum())
                    acc[t][i][1] += float(d[m].sum())
                    acc[t][i][2] += int(m.sum())
    p("| technique | " + " | ".join(f"{a}-{b if b < 10000 else '…'} px" for a, b in BANDS) + " |")
    p("|---|" + "---|" * len(BANDS))
    for t in E1_TECHS:
        p(f"| {TECH_LABEL[t]} | " + " | ".join(f"{s / n:.3f} / {b / n:+.3f}" for s, b, n in acc[t]) + " |")
    p("")
    return acc


def sweep_tables():
    p("## E2 option sweeps (mean over sweep views of all scenes; Δ vs the technique default)\n")
    data = {}
    per_scene = {}
    for scene in SCENES:
        rows = read_metrics("sweep_" + scene)
        for name, r in rows.items():
            for tag in ("_xe_", "_co_"):
                if tag in name:
                    view, var = name.split(tag)
                    key = tag.strip("_") + "_" + var
                    data.setdefault(key, []).append((scene, view, r))
                    per_scene.setdefault((key, scene), []).append(r)
    order = list(dict.fromkeys(k for k in data))

    def stats(rs):
        return (np.mean([r["v_bias"] for r in rs]), np.mean([r["v_mae"] for r in rs]),
                np.mean([r["v_rmse"] for r in rs]), np.mean([r["bent_angle_deg"] for r in rs]),
                statistics.median([r["gpu_ms"] for r in rs]))

    for prefix, title in (("xe", "XeGTAO"), ("co", "CORTAO")):
        base = stats([r for _, _, r in data[prefix + "_default"]])
        base_real = stats([r for s, v, r in data[prefix + "_default"] if s != "analytic"])
        base_an = stats([r for s, v, r in data[prefix + "_default"] if s == "analytic"])
        p(f"### {title}\n")
        p("| variant | bias (all) | MAE (all) | ΔMAE analytic | ΔMAE real | RMSE | bent° | GPU ms | ΔGPU ms |")
        p("|---|---|---|---|---|---|---|---|---|")
        for k in order:
            if not k.startswith(prefix + "_"):
                continue
            s = stats([r for _, _, r in data[k]])
            sr = stats([r for sc, v, r in data[k] if sc != "analytic"])
            sa = stats([r for sc, v, r in data[k] if sc == "analytic"])
            p(f"| {k[3:]} | {s[0]:+.3f} | {s[1]:.4f} | {sa[1] - base_an[1]:+.4f} | {sr[1] - base_real[1]:+.4f} | {s[2]:.3f} | "
              f"{s[3]:.1f} | {s[4]:.3f} | {s[4] - base[4]:+.3f} |")
        p("")
    return data


if __name__ == "__main__":
    accuracy_tables()
    edge_analysis()
    sweep_tables()
    with open(os.path.join(OUT, "static_summary.md"), "w", encoding="utf-8") as f:
        f.write(out.getvalue())

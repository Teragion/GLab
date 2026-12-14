"""Static figures for docs/cortao_vs_xegtao_report.md (E1 accuracy, crops, analytic tiles, option sweeps, charts).

    python tools/report_cortao_gtao/figures_static.py
"""
import os
import statistics
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DOC_IMG, read_metrics, image_of, load_v, load_rgb, to_img, diverging, crop, label, grid, fit,  # noqa: E402
                    save, box_blur)
import mplchart as mc  # noqa: E402

DIFF_RANGE = 0.25


def vis_tile(row, w, title, box=None):
    img = load_rgb(image_of(row))
    if box:
        img = crop(img, box)
    return label(fit(img, w), title)


def diff_tile(row, ref_row, w, title, box=None, blur=1):
    d = box_blur(load_v(image_of(row)) - load_v(image_of(ref_row)), blur)
    img = diverging(d, DIFF_RANGE)
    if box:
        img = crop(img, box)
    return label(fit(img, w), title)


def fig_accuracy(scene, view, name):
    m = read_metrics("accuracy_" + scene)
    ref = m[f"{view}_rtao_ref"]
    xe, co = m[f"{view}_xegtao"], m[f"{view}_cortao"]
    W = 600
    tiles = [
        vis_tile(ref, W, "RTAO reference (256 spp)"),
        vis_tile(xe, W, f"XeGTAO default   MAE {xe['v_mae']:.3f}  bias {xe['v_bias']:+.3f}"),
        vis_tile(co, W, f"CORTAO default   MAE {co['v_mae']:.3f}  bias {co['v_bias']:+.3f}"),
        label(fit(load_rgb(image_of(xe, "lit")), W), "Final lighting (XeGTAO)"),
        diff_tile(xe, ref, W, "XeGTAO − reference (blue = too dark, red = too bright, ±0.25)"),
        diff_tile(co, ref, W, "CORTAO − reference"),
    ]
    save(grid(tiles, 3), name)


def box43(x0, y0, wf):
    """Normalized crop box with a 4:3 pixel aspect on a 16:9 frame."""
    hf = wf * (16 / 9) * 0.75
    return (x0, y0, x0 + wf, y0 + hf)


CROPS = [
    # (scene, view, box, caption)
    ("san_miguel", "grazing_legs", box43(0.52, 0.42, 0.43), "San Miguel chair legs (grazing)"),
    ("bistro", "dining_room", box43(0.0, 0.50, 0.37), "Bistro dining room chairs"),
    ("sponza", "side_arcade", box43(0.0, 0.50, 0.37), "Sponza curtain and floor crease"),
    ("bistro", "bar_counter", box43(0.0, 0.52, 0.36), "Bistro bar counter (close-up)"),
    ("sponza", "lion", box43(0.0, 0.10, 0.30), "Sponza column at the left screen edge"),
    ("san_miguel", "canopy", box43(0.35, 0.30, 0.30), "San Miguel canopy (alpha leaves)"),
]


def fig_crops():
    W = 380
    rows = []
    for scene, view, box, cap in CROPS:
        m = read_metrics("accuracy_" + scene)
        ref = m[f"{view}_rtao_ref"]
        rows.append(vis_tile(ref, W, cap + ": RTAO", box))
        for t, lab in (("xegtao", "XeGTAO"), ("cortao", "CORTAO"), ("cortao_refcap", "CORTAO refCap")):
            rows.append(vis_tile(m[f"{view}_{t}"], W, lab, box))
        for t, lab in (("xegtao", "XeGTAO − reference"), ("cortao", "CORTAO − reference")):
            rows.append(diff_tile(m[f"{view}_{t}"], ref, W, lab, box))
    # two figures to keep each readable
    save(grid(rows[:18], 6), "crops_a.jpg")
    save(grid(rows[18:], 6), "crops_b.jpg")


def fig_analytic():
    m = read_metrics("accuracy_analytic")
    W = 320
    tiles = []
    for view, cap in (("bowl90", "Hemispherical bowl V=0.5"), ("sphere", "Sphere on the floor"), ("disk", "Floating thin disk"), ("groove60", "60° V-groove")):
        ref = m[f"{view}_rtao_ref"]
        tiles.append(vis_tile(ref, W, cap + ": reference"))
        for t, lab in (("xegtao", "XeGTAO"), ("xegtao_gt", "XeGTAO GT"), ("cortao", "CORTAO"), ("cortao_refcap", "CORTAO refCap")):
            r = m[f"{view}_{t}"]
            tiles.append(vis_tile(r, W, f"{lab}  MAE {r['v_mae']:.3f}"))
    save(grid(tiles, 5), "analytic_tiles.jpg")


def sweep_row(scene, view, variants, box, W=360):
    m = read_metrics("sweep_" + scene)
    out = []
    for key, lab in variants:
        r = m[f"{view}_{key}"]
        out.append(vis_tile(r, W, f"{lab}  MAE {r['v_mae']:.3f}  {r['gpu_ms']:.2f} ms", box))
    return out


def fig_sweeps():
    box = (0.02, 0.55, 0.40, 0.98)
    t = []
    t += sweep_row("bistro", "dining_room", [("co_s4", "CORTAO 4 samples"), ("co_s8", "8 samples"), ("co_default", "16 samples (default)"), ("co_s32", "32 samples")], box)
    t += sweep_row("bistro", "dining_room", [("co_filt0", "filter off"), ("co_filt1", "filter small"), ("co_default", "filter large (default)"), ("co_st", "+ spatiotemporal filter")], box)
    t += sweep_row("bistro", "dining_room", [("xe_q0", "XeGTAO Low"), ("xe_q1", "Medium"), ("xe_default", "High (default)"), ("xe_q3", "Ultra")], box)
    t += sweep_row("bistro", "dining_room", [("xe_dn0", "denoise 0"), ("xe_default", "denoise 1 (default)"), ("xe_dn3", "denoise 3"), ("xe_gt", "GT preset")], box)
    save(grid(t, 4), "sweep_quality.jpg")

    box = (0.52, 0.42, 1.0, 1.0)
    t = sweep_row("san_miguel", "grazing_legs", [
        ("co_cap01", "CORTAO cap 0.1"), ("co_default", "cap 0.2 (default)"), ("co_cap05", "cap 0.5"),
        ("co_refcap", "refCap 1.0"), ("co_screenonly", "screen radius only")], box, W=340)
    t += sweep_row("san_miguel", "grazing_legs", [
        ("xe_default", "XeGTAO default"), ("xe_gt", "GT preset"), ("xe_thin07", "thinOccluder 0.7"),
        ("xe_fr01", "falloff 0.1"), ("xe_slice_jac", "slice + Jacobian")], box, W=340)
    save(grid(t, 5), "sweep_radius_heuristics.jpg")


# ---------------------------------------------------------------------------------------------------------------
# charts
# ---------------------------------------------------------------------------------------------------------------

def sweep_data():
    data = {}
    for scene in ("analytic", "sponza", "bistro", "san_miguel"):
        for name, r in read_metrics("sweep_" + scene).items():
            for tag in ("_xe_", "_co_"):
                if tag in name:
                    view, var = name.split(tag)
                    data.setdefault(tag.strip("_") + "_" + var, []).append((scene, r))
    return data


COST_LABELS = {
    "xe_q0": "Low", "xe_q1": "Medium", "xe_default": "High (default)", "xe_q3": "Ultra", "xe_dn0": "denoise 0",
    "xe_dn3": "denoise 3", "xe_gt": "GT", "xe_fp32": "fp32",
    "co_s4": "4 samples", "co_s8": "8", "co_default": "16 (default)", "co_s32": "32", "co_s8r8": "8×8 rays",
    "co_filt0": "filter off", "co_st": "+st", "co_nolut": "no LUT", "co_mip_m8": "mipBias −8", "co_refcap": "refCap",
}
# label offsets in points (x, y); negative x = right-aligned to the left of the point
LABEL_OFFSET = {"xe_dn0": (6, -11), "xe_gt": (6, 5), "co_filt0": (7, -3), "xe_dn3": (6, -12), "co_st": (-6, 5), "co_s8r8": (6, -11),
                "co_refcap": (6, -11), "xe_fp32": (-6, -11), "co_nolut": (6, 5), "co_s8": (6, 5), "co_default": (7, 6), "xe_default": (-6, 6)}


def chart_cost_quality(data):
    pts = []
    for k, rs in data.items():
        real = [r for s, r in rs if s != "analytic"]
        if k.endswith(("_bft_m1", "_mip0")):     # pathological settings, off scale
            continue
        pts.append((k, statistics.median(r["gpu_ms"] for _, r in rs), float(np.mean([r["v_mae"] for r in real]))))
    fig, ax = mc.figure(8.0, 4.9)
    mc.title(ax, "Cost vs. error: option sweep",
             "1920×1080, RTX 5090; single-frame MAE = mean of 9 real-scene views; lower left is better")
    for tech, col, name in (("xe", mc.BLUE, "XeGTAO variants"), ("co", mc.ORANGE, "CORTAO variants")):
        small = [(x, y) for k, x, y in pts if k.startswith(tech) and k not in COST_LABELS]
        big = [(x, y) for k, x, y in pts if k.startswith(tech) and k in COST_LABELS]
        mc.points(ax, *zip(*small), col, size=5.5, alpha=0.75)
        mc.points(ax, *zip(*big), col, size=8, label=name)
    for k, x, y in pts:
        if k in COST_LABELS:
            dx, dy = LABEL_OFFSET.get(k, (7, -3))
            ax.annotate(COST_LABELS[k], (x, y), xytext=(dx, dy), textcoords="offset points", ha="right" if dx < 0 else "left", fontsize=9)
    ax.set_xlim(0.05, 0.34)
    ax.set_ylim(0.055, 0.11)
    ax.set_xlabel("AO GPU time (ms, median over views)")
    ax.set_ylabel("Single-frame MAE vs. RTAO")
    ax.xaxis.set_major_formatter("{x:.2f}")
    ax.yaxis.set_major_formatter("{x:.2f}")
    ax.grid(True, axis="x", color="#f0f0f0")
    ax.legend(loc="upper right", ncols=2)
    ax.annotate("small dots = single-heuristic variants without a label", (1, 0), xycoords="axes fraction", xytext=(0, 6),
                textcoords="offset points", ha="right", fontsize=8.5, color=mc.TEXT2)
    mc.save(fig, os.path.join(DOC_IMG, "chart_cost_quality.svg"))


BANDS = [(0, 16), (16, 48), (48, 96), (96, 192), (192, 10000)]


def chart_edge():
    techs = [("xegtao", "XeGTAO", mc.BLUE), ("cortao", "CORTAO", mc.ORANGE), ("cortao_refcap", "CORTAO refCap", mc.AQUA)]
    acc = {t: [[0.0, 0] for _ in BANDS] for t, _, _ in techs}
    dist = None
    for scene in ("sponza", "bistro", "san_miguel"):
        m = read_metrics("accuracy_" + scene)
        for name in m:
            if not name.endswith("_rtao_ref"):
                continue
            v = name[: -len("_rtao_ref")]
            ref = load_v(image_of(m[name]))
            valid = ref > 0.0   # sky is 0 in the visibility view of every technique
            if dist is None:
                h, w = ref.shape
                yy, xx = np.mgrid[0:h, 0:w]
                dist = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy))
            for t, _, _ in techs:
                d = load_v(image_of(m[f"{v}_{t}"])) - ref
                for i, (a, b) in enumerate(BANDS):
                    msk = valid & (dist >= a) & (dist < b)
                    acc[t][i][0] += float(d[msk].sum())
                    acc[t][i][1] += int(msk.sum())
    labels = ["0–16", "16–48", "48–96", "96–192", "> 192"]
    fig, ax = mc.figure(6.8, 3.9)
    mc.title(ax, "Screen edges: mean visibility bias vs. distance to the nearest screen edge",
             "18 real-scene views, single frame; test − reference (> 0 = too bright)")
    x = np.arange(len(BANDS))
    width = 0.26
    for j, (t, lab, col) in enumerate(techs):
        mc.bars(ax, x + (j - 1) * width, [a / n for a, n in acc[t]], width, col, lab, fmt="{:.3f}", fontsize=7.5)
    ax.set_ylim(0, 0.075)
    ax.set_yticks(np.arange(4) * 0.02)
    ax.yaxis.set_major_formatter("{x:+.2f}")
    ax.set_ylabel("Mean visibility bias")
    ax.set_xticks(x, labels)
    ax.set_xlabel("Distance to the screen edge (px)")
    ax.legend(ncols=3, loc="upper right")
    mc.save(fig, os.path.join(DOC_IMG, "chart_edge_bias.svg"))
    return acc


if __name__ == "__main__":
    os.makedirs(DOC_IMG, exist_ok=True)
    fig_accuracy("sponza", "side_arcade", "accuracy_sponza_side_arcade.jpg")
    fig_accuracy("bistro", "dining_room", "accuracy_bistro_dining_room.jpg")
    fig_accuracy("san_miguel", "grazing_legs", "accuracy_san_miguel_grazing_legs.jpg")
    fig_accuracy("san_miguel", "canopy", "accuracy_san_miguel_canopy.jpg")
    fig_crops()
    fig_analytic()
    fig_sweeps()
    chart_cost_quality(sweep_data())
    acc = chart_edge()
    for t, bands in acc.items():
        print(t, [f"{a / n:+.4f}" for a, n in bands])

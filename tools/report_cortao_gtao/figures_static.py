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
import svgchart as sc  # noqa: E402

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
        vis_tile(ref, W, "RTAO 参考（256 spp）"),
        vis_tile(xe, W, f"XeGTAO 默认   MAE {xe['v_mae']:.3f}  bias {xe['v_bias']:+.3f}"),
        vis_tile(co, W, f"CORTAO 默认   MAE {co['v_mae']:.3f}  bias {co['v_bias']:+.3f}"),
        label(fit(load_rgb(image_of(xe, "lit")), W), "最终光照（XeGTAO）"),
        diff_tile(xe, ref, W, "XeGTAO − 参考（蓝 = 过暗，红 = 过亮，±0.25）"),
        diff_tile(co, ref, W, "CORTAO − 参考"),
    ]
    save(grid(tiles, 3), name)


def box43(x0, y0, wf):
    """Normalized crop box with a 4:3 pixel aspect on a 16:9 frame."""
    hf = wf * (16 / 9) * 0.75
    return (x0, y0, x0 + wf, y0 + hf)


CROPS = [
    # (scene, view, box, caption)
    ("san_miguel", "grazing_legs", box43(0.52, 0.42, 0.43), "San Miguel 椅腿（掠射）"),
    ("bistro", "dining_room", box43(0.0, 0.50, 0.37), "Bistro 餐厅椅子"),
    ("sponza", "side_arcade", box43(0.0, 0.50, 0.37), "Sponza 帘子与地面折线"),
    ("bistro", "bar_counter", box43(0.0, 0.52, 0.36), "Bistro 吧台（近景）"),
    ("sponza", "lion", box43(0.0, 0.10, 0.30), "Sponza 屏幕左缘立柱"),
    ("san_miguel", "canopy", box43(0.35, 0.30, 0.30), "San Miguel 树冠（alpha 叶片）"),
]


def fig_crops():
    W = 380
    rows = []
    for scene, view, box, cap in CROPS:
        m = read_metrics("accuracy_" + scene)
        ref = m[f"{view}_rtao_ref"]
        rows.append(vis_tile(ref, W, cap + "：RTAO", box))
        for t, lab in (("xegtao", "XeGTAO"), ("cortao", "CORTAO"), ("cortao_refcap", "CORTAO refCap")):
            rows.append(vis_tile(m[f"{view}_{t}"], W, lab, box))
        for t, lab in (("xegtao", "XeGTAO − 参考"), ("cortao", "CORTAO − 参考")):
            rows.append(diff_tile(m[f"{view}_{t}"], ref, W, lab, box))
    # two figures to keep each readable
    save(grid(rows[:18], 6), "crops_a.jpg")
    save(grid(rows[18:], 6), "crops_b.jpg")


def fig_analytic():
    m = read_metrics("accuracy_analytic")
    W = 320
    tiles = []
    for view, cap in (("bowl90", "半球碗 V=0.5"), ("sphere", "地面上的球"), ("disk", "悬浮薄圆盘"), ("groove60", "60° V 形槽")):
        ref = m[f"{view}_rtao_ref"]
        tiles.append(vis_tile(ref, W, cap + "：参考"))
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
    t += sweep_row("bistro", "dining_room", [("co_s4", "CORTAO 4 采样"), ("co_s8", "8 采样"), ("co_default", "16 采样（默认）"), ("co_s32", "32 采样")], box)
    t += sweep_row("bistro", "dining_room", [("co_filt0", "filter 关"), ("co_filt1", "filter small"), ("co_default", "filter large（默认）"), ("co_st", "+ 共享时空滤波")], box)
    t += sweep_row("bistro", "dining_room", [("xe_q0", "XeGTAO Low"), ("xe_q1", "Medium"), ("xe_default", "High（默认）"), ("xe_q3", "Ultra")], box)
    t += sweep_row("bistro", "dining_room", [("xe_dn0", "denoise 0"), ("xe_default", "denoise 1（默认）"), ("xe_dn3", "denoise 3"), ("xe_gt", "GT 预设")], box)
    save(grid(t, 4), "sweep_quality.jpg")

    box = (0.52, 0.42, 1.0, 1.0)
    t = sweep_row("san_miguel", "grazing_legs", [
        ("co_cap01", "CORTAO cap 0.1"), ("co_default", "cap 0.2（默认）"), ("co_cap05", "cap 0.5"),
        ("co_refcap", "refCap 1.0"), ("co_screenonly", "仅屏幕半径（上游）")], box, W=340)
    t += sweep_row("san_miguel", "grazing_legs", [
        ("xe_default", "XeGTAO 默认"), ("xe_gt", "GT 预设"), ("xe_thin07", "thinOccluder 0.7"),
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
    "xe_q0": "Low", "xe_q1": "Medium", "xe_default": "High（默认）", "xe_q3": "Ultra", "xe_dn0": "denoise 0",
    "xe_dn3": "denoise 3", "xe_gt": "GT", "xe_fp32": "fp32",
    "co_s4": "4 采样", "co_s8": "8", "co_default": "16（默认）", "co_s32": "32", "co_s8r8": "8×8 光线",
    "co_filt0": "filter 关", "co_st": "+st", "co_nolut": "无 LUT", "co_mip_m8": "mipBias −8", "co_refcap": "refCap",
}
LABEL_OFFSET = {"xe_dn0": (6, 14), "xe_gt": (6, -8), "co_filt0": (8, 4), "xe_dn3": (6, 16), "co_st": (-8, -8), "co_s8r8": (6, 14), "co_refcap": (6, 14),
                "xe_fp32": (-8, 14), "co_nolut": (6, -8), "co_s8": (6, -8), "co_default": (8, -10), "xe_default": (-8, -10)}


def chart_cost_quality(data):
    pts = []
    for k, rs in data.items():
        real = [r for s, r in rs if s != "analytic"]
        if k.endswith(("_bft_m1", "_mip0")):     # pathological settings, off scale
            continue
        pts.append((k, statistics.median(r["gpu_ms"] for _, r in rs), float(np.mean([r["v_mae"] for r in real]))))
    s = sc.Svg(760, 460, "成本 vs 误差：选项扫参（1920×1080，RTX 5090；MAE 为 9 个真实场景视角的平均）")
    ax = sc.Axes(s, 80, 60, 730, 390, (0.05, 0.34), (0.055, 0.11), "AO GPU 时间（ms，各视角中位数）", "单帧 MAE vs RTAO",
                 yfmt="{:.3f}", xfmt="{:.2f}")
    for k, x, y in pts:
        col = sc.C_XE if k.startswith("xe") else sc.C_CO
        big = k in COST_LABELS
        s.circle(ax.X(x), ax.Y(y), 5 if big else 3.5, col, tip=f"{k}: {x:.3f} ms, MAE {y:.4f}")
        if big:
            dx, dy = LABEL_OFFSET.get(k, (8, 4))
            s.text(ax.X(x) + dx, ax.Y(y) + dy, COST_LABELS[k], size=11, anchor="end" if dx < 0 else "start")
    s.legend(90, 440, [("XeGTAO 变体", sc.C_XE), ("CORTAO 变体", sc.C_CO)])
    s.text(730, 440, "小点 = 未标注的单项启发式变体；越靠左下越好", size=11, fill=sc.TEXT2, anchor="end")
    s.save(os.path.join(DOC_IMG, "chart_cost_quality.svg"))


BANDS = [(0, 16), (16, 48), (48, 96), (96, 192), (192, 10000)]


def chart_edge():
    techs = [("xegtao", "XeGTAO", sc.C_XE), ("cortao", "CORTAO", sc.C_CO), ("cortao_refcap", "CORTAO refCap", sc.C_C3)]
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
    s = sc.Svg(640, 380, "屏幕边缘：平均偏差（测试 − 参考）随到最近屏幕边的距离")
    labels = ["0–16", "16–48", "48–96", "96–192", ">192"]
    ax = sc.Axes(s, 80, 60, 610, 300, (-0.5, 4.5), (0.0, 0.07), "到屏幕边缘的距离（px）", "平均偏差 V（正 = 偏亮）",
                 yfmt="{:.2f}", xticks=[])
    for i, lab in enumerate(labels):
        s.text(ax.X(i), 316, lab, fill=sc.TEXT2, anchor="middle", size=11)
    bw = 0.25
    for j, (t, lab, col) in enumerate(techs):
        for i in range(len(BANDS)):
            val = acc[t][i][0] / acc[t][i][1]
            x0 = ax.X(i - 1.5 * bw + j * bw) + 1
            x1 = ax.X(i - 0.5 * bw + j * bw) - 1
            s.rect(x0, ax.Y(val), x1 - x0, ax.Y(0) - ax.Y(val), col, tip=f"{lab} {labels[i]} px: {val:+.4f}", rx=2)
    s.legend(90, 360, [(lab, col) for _, lab, col in techs])
    s.save(os.path.join(DOC_IMG, "chart_edge_bias.svg"))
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

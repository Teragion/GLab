"""Dynamic analysis for docs/cortao_vs_xegtao_report.md: robot (animated objects), strafe (camera motion),
distance (radius vs camera distance) and flicker (temporal noise). Prints tables and writes figures.

    python tools/report_cortao_gtao/analyze_dynamic.py [robot] [strafe] [distance] [flicker] [converged]
"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (OUT, DOC_IMG, load_v, load_lum, load_rgb, to_img, diverging, heat, crop, label, grid, fit, save,  # noqa: E402
                    box_blur)
import svgchart as sc  # noqa: E402

DYN = os.path.join(OUT, "dyn")
NAMES = {"none": "无 AO", "xegtao": "XeGTAO", "cortao": "CORTAO", "cortao_st": "CORTAO + 共享时空滤波",
         "cortao_filt0": "CORTAO filter 关", "xegtao_dn0": "XeGTAO denoise 0", "xegtao_dn3": "XeGTAO denoise 3",
         "cortao_filt1": "CORTAO filter small", "cortao_s8r8": "CORTAO 8 采样 × 8 光线"}


def roi_slice(a, box):
    h, w = a.shape[:2]
    return a[int(box[1] * h):int(box[3] * h), int(box[0] * w):int(box[2] * w)]


def motion_table(exp, configs, roi, title):
    D = os.path.join(DYN, exp)
    print(f"\n## {title}\n")
    print("| config | vis: MAE move−frozen (ROI) | vis: blurred (ROI) | vis: whole frame | lit: MAE (ROI) | lit: blurred (ROI) | lit: whole frame |")
    print("|---|---|---|---|---|---|---|")
    res = {}
    for name in configs:
        row = []
        for tag, loader in (("vis", load_v), ("lit", load_lum)):
            vals = []
            for idx in ("000", "004"):
                mv = loader(f"{D}/{name}_{tag}_move_{idx}.png")
                fr = loader(f"{D}/{name}_{tag}_frozen_{idx}.png")
                d = mv - fr
                vals.append((np.abs(roi_slice(d, roi)).mean(), np.abs(roi_slice(box_blur(d, 3), roi)).mean(), np.abs(d).mean()))
            row += list(np.mean(vals, axis=0))
        res[name] = row
        print(f"| {NAMES[name]} | " + " | ".join(f"{v:.4f}" for v in row) + " |")
    return res


ROBOT_ROI = (0.36, 0.18, 0.66, 0.66)
ROBOT_CROP = (0.33, 0.15, 0.69, 0.79)   # ~4:3 on 16:9 (0.36 x 0.64)


def robot():
    configs = ["none", "xegtao", "cortao", "cortao_filt0", "cortao_st"]
    res = motion_table("robot", configs, ROBOT_ROI, "Robot: moving (30 frames after motion starts) vs frozen pose with converged history")
    D = os.path.join(DYN, "robot")
    W = 400
    tiles = []
    for name in ["xegtao", "cortao", "cortao_st"]:
        mv = load_v(f"{D}/{name}_vis_move_004.png")
        fr = load_v(f"{D}/{name}_vis_frozen_004.png")
        tiles.append(label(fit(crop(to_img(mv), ROBOT_CROP), W), f"{NAMES[name]}：运动中"))
        tiles.append(label(fit(crop(to_img(fr), ROBOT_CROP), W), "同一姿态冻结（历史收敛）"))
        tiles.append(label(fit(crop(diverging(box_blur(mv - fr, 1), 0.25), ROBOT_CROP), W), "运动 − 冻结（AO 缓冲）"))
    save(grid(tiles, 3), "robot_ao_buffer.jpg")

    tiles = []
    for name in ["none", "xegtao", "cortao", "cortao_st"]:
        mv = load_rgb(f"{D}/{name}_lit_move_004.png")
        mvl = load_lum(f"{D}/{name}_lit_move_004.png")
        frl = load_lum(f"{D}/{name}_lit_frozen_004.png")
        tiles.append(label(fit(crop(mv, ROBOT_CROP), W), f"{NAMES[name]}：最终画面（TAA）"))
        tiles.append(label(fit(crop(heat(np.abs(box_blur(mvl - frl, 1)), 0.08), ROBOT_CROP), W), "|运动 − 冻结|（亮度，0–0.08）"))
    save(grid(tiles, 4), "robot_lit.jpg")
    return res


STRAFE_ROI = (0.0, 0.0, 1.0, 1.0)


def strafe():
    configs = ["none", "xegtao", "cortao", "cortao_filt0", "cortao_st"]
    res = motion_table("strafe", configs, STRAFE_ROI, "Strafe 2 m/s: moving camera vs frozen camera at the same position")
    D = os.path.join(DYN, "strafe")
    W = 470
    box = (0.0, 0.3, 0.5, 1.0)
    tiles = []
    for name in ["xegtao", "cortao", "cortao_st"]:
        mv = load_v(f"{D}/{name}_vis_move_004.png")
        fr = load_v(f"{D}/{name}_vis_frozen_004.png")
        tiles.append(label(fit(crop(to_img(mv), box), W), f"{NAMES[name]}：平移中"))
        tiles.append(label(fit(crop(diverging(box_blur(mv - fr, 1), 0.25), box), W), "平移 − 静止"))
    save(grid(tiles, 2), "strafe_ao_buffer.jpg")
    return res


SCALES = [0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
SPHERE_DIST = 1.3231  # |(0.35, 0.95, 0.85)|


def distance():
    D = os.path.join(DYN, "distance")
    techs = [("xegtao", "XeGTAO", sc.C_XE), ("cortao", "CORTAO", sc.C_CO), ("cortao_refcap", "CORTAO refCap", sc.C_C3)]
    print("\n## Distance: analytic sphere on the floor, single frame vs progressive RTAO\n")
    print("occlusion ratio = sum(1 - V_test) / sum(1 - V_ref) over non-sky pixels (1 = all reference occlusion reproduced)\n")
    print("| distance (m) | " + " | ".join(f"{t} ratio / MAE" for t, _, _ in techs) + " | xegtao_gt ratio / MAE |")
    print("|---|" + "---|" * (len(techs) + 1))
    series = {t: [] for t, _, _ in techs}
    tiles = []
    for s in SCALES:
        ref = load_v(f"{D}/s{s:.2f}_rtao_ref.png")
        valid = ref > 0
        occ_ref = (1 - ref[valid]).sum()
        cells = []
        for t, _, _ in techs + [("xegtao_gt", "", "")]:
            v = load_v(f"{D}/s{s:.2f}_{t}.png")[valid]
            ratio = (1 - v).sum() / occ_ref
            mae = np.abs(v - ref[valid]).mean()
            cells.append(f"{ratio:.2f} / {mae:.3f}")
            if t in series:
                series[t].append((s * SPHERE_DIST, ratio, mae))
        print(f"| {s * SPHERE_DIST:.2f} | " + " | ".join(cells) + " |")
    for s in (0.35, 0.75, 1.5, 3.0):
        row = [label(fit(load_rgb(f"{D}/s{s:.2f}_rtao_ref.png"), 300), f"{s * SPHERE_DIST:.2f} m：RTAO")]
        for t, lab, _ in techs:
            row.append(label(fit(load_rgb(f"{D}/s{s:.2f}_{t}.png"), 300), lab))
        tiles += row
    save(grid(tiles, 4), "distance_sphere.jpg")

    svg = sc.Svg(640, 380, "相机距离 vs 复现的遮蔽量：地面上的球（R = 0.5 m，单帧）")
    ax = sc.Axes(svg, 80, 60, 610, 300, (0.4, 4.2), (0.0, 1.4), "相机到球-地面接触点的距离（m，对数）", "Σ(1−V) / Σ(1−V参考)",
                 logx=True, yfmt="{:.1f}", xticks=[0.5, 1, 2, 4])
    svg.line(80, ax.Y(1), 610, ax.Y(1), stroke="#9e9e9e", dash="5 4")
    for t, lab, col in techs:
        pts = [(ax.X(x), ax.Y(b)) for x, b, _ in series[t]]
        svg.polyline(pts, col, 2)
        for (x, b, m), (px, py) in zip(series[t], pts):
            svg.circle(px, py, 4.5, col, tip=f"{lab} {x:.2f} m: occlusion ratio {b:.2f}, MAE {m:.3f}")
    zfull = 0.5 / 0.2247
    svg.line(ax.X(zfull), 60, ax.X(zfull), 300, stroke=sc.C_CO, dash="4 4")
    svg.text(ax.X(zfull) - 4, 290, "CORTAO 0.2 cap 达到 R（z≈2.2 m）", size=11, fill=sc.TEXT2, anchor="end")
    svg.legend(90, 360, [(lab, col) for _, lab, col in techs])
    svg.save(os.path.join(DOC_IMG, "chart_distance.svg"))


FLICKER_SCENES = ["sponza", "bistro", "san_miguel"]
FLICKER_CONFIGS = ["xegtao", "xegtao_dn0", "xegtao_dn3", "cortao", "cortao_filt0", "cortao_filt1", "cortao_s8r8", "cortao_st"]


def flicker():
    D = os.path.join(DYN, "flicker")
    print("\n## Flicker: static scene, temporal noise on. Raw AO buffer (TAA off, 32 frames) and lit (TAA on, 32 frames)\n")
    print("| scene | config | 1-frame MAE vs ref | 32-frame mean MAE vs ref | temporal σ (raw) | EMA(α=0.1) residual σ | lit frame-to-frame |Δ| (×1e-3) |")
    print("|---|---|---|---|---|---|---|")
    res = {}
    for scene in FLICKER_SCENES:
        ref = load_v(f"{D}/{scene}_rtao_ref_vis.png")
        valid = ref > 0
        for name in FLICKER_CONFIGS:
            frames = np.stack([load_v(p) for p in sorted(glob.glob(f"{D}/{scene}_{name}_vis_0*.png"))])
            mean = frames.mean(0)
            std = frames.std(0)
            ema = frames[0].copy()
            emas = []
            for f in frames[1:]:
                ema = ema + 0.1 * (f - ema)
                emas.append(ema.copy())
            ema_std = np.stack(emas[-16:]).std(0)
            lit = np.stack([load_lum(p) for p in sorted(glob.glob(f"{D}/{scene}_{name}_lit_0*.png"))])
            lit_d = np.abs(np.diff(lit, axis=0)).mean()
            r = (np.abs(frames[0] - ref)[valid].mean(), np.abs(mean - ref)[valid].mean(), std[valid].mean(),
                 ema_std[valid].mean(), lit_d * 1e3)
            res[(scene, name)] = (r, std, mean)
            print(f"| {scene} | {NAMES[name]} | " + " | ".join(f"{v:.4f}" for v in r[:4]) + f" | {r[4]:.2f} |")
    # figure: temporal sigma maps for the bistro dining room
    W = 460
    box = (0.0, 0.45, 0.5, 1.0)
    tiles = []
    for name in ["xegtao", "cortao", "cortao_filt0", "cortao_st"]:
        r, std, mean = res[("bistro", name)]
        tiles.append(label(fit(crop(to_img(load_v(sorted(glob.glob(f"{D}/bistro_{name}_vis_0*.png"))[0])), box), W),
                           f"{NAMES[name]}：单帧"))
    for name in ["xegtao", "cortao", "cortao_filt0", "cortao_st"]:
        r, std, mean = res[("bistro", name)]
        tiles.append(label(fit(crop(heat(std, 0.15), box), W), f"时间标准差 σ（0–0.15），均值 {r[2]:.3f}"))
    save(grid(tiles, 4), "flicker_sigma.jpg")
    return res


CONV_VIEWS = {
    "sponza": ["courtyard", "foliage_chain", "upper_vaults", "side_arcade", "lion", "grazing_floor"],
    "bistro": ["cafe_corner", "elevated_street", "long_street", "dining_room", "bar_counter", "door_to_terrace"],
    "san_miguel": ["courtyard", "dining_trees", "table_closeup", "canopy", "grazing_legs", "vine_arch"],
}


def converged():
    """32-frame means of the raw AO buffer (temporal noise on) vs the E1 RTAO reference: the accuracy a static camera
    converges to under TAA, next to the single-frame error."""
    from common import read_metrics, image_of
    D = os.path.join(DYN, "converged")
    print("\n## Converged accuracy (mean of 32 frames, temporal noise on) vs single frame\n")
    print("| scene | view | XeGTAO 1 frame MAE | XeGTAO 32-frame bias / MAE | CORTAO 1 frame MAE | CORTAO 32-frame bias / MAE |")
    print("|---|---|---|---|---|---|")
    per_scene = {}
    means = {}
    for scene, views in CONV_VIEWS.items():
        m = read_metrics("accuracy_" + scene)
        for i, view in enumerate(views, start=1):
            ref = load_v(image_of(m[f"{view}_rtao_ref"]))
            valid = ref > 0
            cells = []
            for name in ("xegtao", "cortao"):
                files = sorted(glob.glob(f"{D}/{scene}_p{i}_{name}_0*.png"))
                frames = np.stack([load_v(p) for p in files])
                mean = frames.mean(0)
                means[(scene, view, name)] = mean
                d1 = (frames[0] - ref)[valid]
                dm = (mean - ref)[valid]
                cells += [f"{np.abs(d1).mean():.3f}", f"{dm.mean():+.3f} / {np.abs(dm).mean():.3f}"]
                per_scene.setdefault((scene, name), []).append((np.abs(d1).mean(), dm.mean(), np.abs(dm).mean()))
            print(f"| {scene} | {view} | " + " | ".join(cells) + " |")
    print("\n| scene | XeGTAO 1-frame / converged MAE (bias) | CORTAO 1-frame / converged MAE (bias) |")
    print("|---|---|---|")
    for scene in CONV_VIEWS:
        cells = []
        for name in ("xegtao", "cortao"):
            a = np.array(per_scene[(scene, name)])
            cells.append(f"{a[:, 0].mean():.3f} / {a[:, 2].mean():.3f} ({a[:, 1].mean():+.3f})")
        print(f"| {scene} | " + " | ".join(cells) + " |")

    # chart: single frame vs converged MAE per scene
    svg = sc.Svg(640, 380, "单帧 vs 32 帧收敛后的 MAE（各场景 6 个视角平均，时间噪声开）")
    ax = sc.Axes(svg, 80, 60, 610, 300, (-0.5, 2.5), (0.0, 0.10), "", "MAE vs RTAO", yfmt="{:.2f}", xticks=[])
    labels = {"sponza": "Sponza", "bistro": "Bistro", "san_miguel": "San Miguel"}
    bars = [("xegtao", 0, "XeGTAO 单帧", "#9cc2ee"), ("xegtao", 2, "XeGTAO 收敛", sc.C_XE),
            ("cortao", 0, "CORTAO 单帧", "#f9b896"), ("cortao", 2, "CORTAO 收敛", sc.C_CO)]
    bw = 0.2
    for i, scene in enumerate(CONV_VIEWS):
        svg.text(ax.X(i), 318, labels[scene], fill=sc.TEXT2, anchor="middle", size=12)
        for j, (name, col_i, lab, color) in enumerate(bars):
            val = float(np.array(per_scene[(scene, name)])[:, col_i].mean())
            x0 = ax.X(i - 2 * bw + j * bw) + 1
            x1 = ax.X(i - bw + j * bw) - 1
            svg.rect(x0, ax.Y(val), x1 - x0, ax.Y(0) - ax.Y(val), color, tip=f"{labels[scene]} {lab}: {val:.4f}", rx=2)
    svg.legend(70, 360, [(lab, color) for _, _, lab, color in bars])
    svg.save(os.path.join(DOC_IMG, "chart_converged.svg"))

    # figure: converged error maps
    W = 470
    tiles = []
    for scene, view, box in (("bistro", "dining_room", (0.0, 0.45, 0.5, 1.0)), ("sponza", "side_arcade", (0.0, 0.45, 0.5, 1.0))):
        m = read_metrics("accuracy_" + scene)
        ref = load_v(image_of(m[f"{view}_rtao_ref"]))
        tiles.append(label(fit(crop(to_img(ref), box), W), f"{scene} {view}：RTAO"))
        for name in ("xegtao", "cortao"):
            tiles.append(label(fit(crop(diverging(means[(scene, view, name)] - ref, 0.25), box), W),
                               f"{NAMES[name]}：32 帧均值 − 参考"))
        tiles.append(label(fit(crop(to_img(means[(scene, view, "cortao")]), box), W), "CORTAO 32 帧均值"))
    save(grid(tiles, 4), "converged_error.jpg")


if __name__ == "__main__":
    for t in (sys.argv[1:] or ["robot", "strafe", "distance", "flicker", "converged"]):
        globals()[t]()

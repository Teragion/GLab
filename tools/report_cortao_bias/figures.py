"""Tables, charts and image montages for docs/cortao_bias_perf_report.md.

    python tools/report_cortao_bias/figures.py [tables] [charts] [maps]

Reads out/bias_report/stats/*.json|npz (analyze.py) and out/bias_report/perf<pass>_<scene>_<height>/runs.csv.
Writes out/bias_report/tables.md (numbers quoted in the report) and docs/images/cortao_bias_perf/*.

Charts are static matplotlib SVG with English labels (style in tools/report_cortao_gtao/mplchart.py). Colour follows the
technique: blue = GTAO, orange = CORTAO, aqua = RTAO, yellow = a fourth series; every series is labelled or in a legend,
and the numbers are also in the report's tables.
"""
import glob
import json
import os
import statistics
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "report_cortao_gtao"))   # mplchart, common (image helpers)
sys.path.insert(0, HERE)
import aobn  # noqa: E402
import mplchart as mc  # noqa: E402
from common import diverging, fit, font, grid, label  # noqa: E402
from make_batches import SCENES  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "out", "bias_report")
STATS = os.path.join(OUT, "stats")
DOC_IMG = os.path.join(ROOT, "docs", "images", "cortao_bias_perf")

C_GTAO, C_CORTAO, C_RTAO, C_4TH = mc.BLUE, mc.ORANGE, mc.AQUA, mc.YELLOW
VIEWS = [(scene, view) for scene, (_, views) in SCENES.items() for _, view in views]
HEIGHTS = [1080, 1440, 2160]

# name -> (label, colour)
LABELS = {
    "g22u": "GTAO 2×2", "g32u": "GTAO 3×2", "g33u": "GTAO 3×3", "g63u": "GTAO 6×3", "g93u": "GTAO 9×3",
    "g33u_vt": "GTAO 3×3 view-tangent slices", "g33c": "GTAO 3×3 cos",
    "c8u": "CORTAO 8", "c16u": "CORTAO 16", "c32u": "CORTAO 32", "c16c": "CORTAO 16 cos",
    "c16cc": "CORTAO 16 cos centred", "c16u_cap1": "CORTAO 16 cap 1.0", "c16u_r32": "CORTAO 16 / 32 rays",
    "c16c_r32": "CORTAO 16 / 32 rays cos",
    "rt1u_raw": "RTAO 1 spp raw", "rt1u": "RTAO 1 spp + denoise",
    "rt1c_raw": "RTAO 1 spp raw (cos bent, 1 ray)", "c16u_nofilter": "CORTAO 16 no filter", "g33u_dn0": "GTAO 3×3 denoise 0",
}


def colour(name):
    return C_GTAO if name[0] == "g" else C_CORTAO if name[0] == "c" else C_RTAO


# ----------------------------------------------------------------------------------------------------------------------
# data

def load_stats():
    return {(s, v): json.load(open(os.path.join(STATS, f"{s}_{v}.json"), encoding="utf-8")) for s, v in VIEWS}


def get(d, path):
    for p in path.split("."):
        d = d[p]
    return d


def per_view(stats, cfg, path):
    return [get(d["configs"][cfg], path) for d in stats.values() if cfg in d["configs"]]


def mean(stats, cfg, path):
    return float(np.mean(per_view(stats, cfg, path)))


def binned(stats, cfg, group, key, frac):
    """Pixel-weighted mean over the views of a per-bin statistic (bins without pixels are skipped)."""
    n = len(next(iter(stats.values()))["fractions"][frac])
    num = np.zeros(n); den = np.zeros(n)
    for d in stats.values():
        vals = d["configs"][cfg][group][key]
        for i, (x, w) in enumerate(zip(vals, d["fractions"][frac])):
            if x is not None and w > 0:
                num[i] += x * w * d["valid_fraction"]; den[i] += w * d["valid_fraction"]
    return num / np.maximum(den, 1e-12), den / len(stats)


def occlusion(stats, cfg, cls, key, square=False):
    num = den = 0.0
    for d in stats.values():
        o = d["configs"][cfg]["by_occlusion"][cls]
        x = o[key] ** 2 if square else o[key]
        num += x * o["fraction"]; den += o["fraction"]
    return (num / den) ** 0.5 if square else num / den


def load_perf():
    """{cfg: {height: {scene: median GPU ms over the passes}}} and the real resolutions."""
    samples, sizes = {}, {}
    for d in sorted(glob.glob(os.path.join(OUT, "perf[0-9]_*"))):
        if not os.path.isdir(d) or not os.path.exists(os.path.join(d, "runs.csv")):
            continue
        scene, height = os.path.basename(d).split("_", 1)[1].rsplit("_", 1)
        for name, row in aobn.runs(d).items():
            cfg = name.split("_", 2)[2]          # "<two-word view>_<config>"
            samples.setdefault(cfg, {}).setdefault(int(height), {}).setdefault(scene, []).append(row["gpu_ms"])
            sizes[int(height)] = (int(row["width"]), int(row["height"]))
    perf = {c: {h: {s: statistics.median(v) for s, v in sc_.items()} for h, sc_ in hs.items()} for c, hs in samples.items()}
    spread = {c: {h: {s: (max(v) - min(v)) / statistics.median(v) for s, v in sc_.items()} for h, sc_ in hs.items()}
              for c, hs in samples.items()}
    return perf, spread, sizes


def ms(perf, cfg, height=1080):
    """Median over the three scenes: the screen-space techniques cost the same in every scene, and the median drops the
    Sponza 1080p readings that are inflated by the GPU clocking down under a light load (see the report, section 5)."""
    return float(statistics.median(perf[cfg][height].values()))


# ----------------------------------------------------------------------------------------------------------------------
# tables (Markdown, pasted into the report)

MAIN = ["g22u", "g32u", "g33u", "g63u", "g93u", "c8u", "c16u", "c32u", "c16u_r32", "rt1u"]
BENT = ["g33u", "g33c", "g33u_vt", "c16u", "c16c", "c16cc", "c16u_r32", "c16c_r32", "c16u_cap1"]


def tables():
    stats = load_stats()
    perf, spread, sizes = load_perf()
    L = []
    p = L.append

    p("## reference\n")
    p("| view | mean V | bend cos | bend uni | cos vs uni | seed angle | V<0.6 | 0.6-0.95 | >=0.95 |")
    p("|---|---|---|---|---|---|---|---|---|")
    for (s, v), d in stats.items():
        r = d["reference"]; o = d["configs"]["g33u"]["by_occlusion"]
        p(f"| {s} / {v} | {r['mean_v']:.3f} | {r['bend_cos']:.1f} | {r['bend_uni']:.1f} | {r['cos_vs_uni_angle']:.1f} | "
          f"{r['uni_seed_angle']:.2f} | {o['occluded']['fraction']:.2f} | {o['mid']['fraction']:.2f} | {o['open']['fraction']:.2f} |")

    p("\n## main (mean of 8 views; sigma = RMS over pixels)\n")
    p("| config | V bias | V MAE conv | sigma_V | sigma_V 8f | B err | gain | sigma_B | sigma_B blur5 | sigma_B 8f | 8f ratio | "
      "amb sigma | amb V | amb B | amb MAE | ms 1080 | ms 1440 | ms 2160 |")
    p("|" + "---|" * 18)
    for c in list(LABELS):
        if not per_view(stats, c, "v.bias"):
            continue
        m = lambda path: mean(stats, c, path)  # noqa: E731
        t = " | ".join(f"{ms(perf, c, h):.3f}" if c in perf and len(perf[c].get(h, {})) == len(SCENES) else "-" for h in HEIGHTS)
        p(f"| {LABELS[c]} `{c}` | {m('v.bias'):+.3f} | {m('v.mae_converged'):.3f} | {m('v.sigma'):.3f} | {m('v.sigma_block'):.4f} | "
          f"{m('b.err_converged'):.1f} | {m('b.bend_gain'):.2f} | {m('b.sigma'):.1f} | {m('b.sigma_blur'):.2f} | "
          f"{m('b.sigma_block'):.2f} | {m('b.sigma') / m('b.sigma_block'):.1f} | {m('ambient.both.sigma'):.4f} | "
          f"{m('ambient.v_only.sigma'):.4f} | {m('ambient.b_only.sigma'):.4f} | {m('ambient.both.mae'):.4f} | {t} |")

    p("\n## cosine-bent configs against the uniform reference (B err)\n")
    for c in ["g33c", "c16c", "c16cc", "c16c_r32"]:
        if per_view(stats, c, "b.err_converged_vs_uni_ref"):
            p(f"- {c}: vs cos ref {mean(stats, c, 'b.err_converged'):.2f}, vs uni ref {mean(stats, c, 'b.err_converged_vs_uni_ref'):.2f}")

    p("\n## per view: V bias / V MAE conv / B err / sigma_B\n")
    cols = ["g33u", "c16u", "c16u_cap1", "rt1u"]
    p("| view | " + " | ".join(cols) + " |")
    p("|---|" + "---|" * len(cols))
    for (s, v), d in stats.items():
        cells = []
        for c in cols:
            x = d["configs"][c]
            cells.append(f"{x['v']['bias']:+.3f} / {x['v']['mae_converged']:.3f} / {x['b']['err_converged']:.1f} / {x['b']['sigma']:.1f}")
        p(f"| {s} / {v} | " + " | ".join(cells) + " |")

    p("\n## by occlusion class (pixel-weighted over views): V bias / B err / sigma_V / sigma_B\n")
    cols = ["g33u", "c16u", "c16c", "rt1u"]
    p("| class | " + " | ".join(cols) + " |")
    p("|---|" + "---|" * len(cols))
    for cls in ("open", "mid", "occluded"):
        cells = [f"{occlusion(stats, c, cls, 'bias'):+.3f} / {occlusion(stats, c, cls, 'b_err'):.1f} / "
                 f"{occlusion(stats, c, cls, 'v_sigma', True):.3f} / {occlusion(stats, c, cls, 'b_sigma', True):.1f}" for c in cols]
        p(f"| {cls} | " + " | ".join(cells) + " |")

    for group, frac, key, title in [("by_vref", "vref", "bias", "V bias by V_ref bin"), ("by_depth", "depth", "bias", "V bias by depth"),
                                    ("by_depth", "depth", "mae", "V MAE by depth"), ("by_depth", "depth", "b_err", "B err by depth"),
                                    ("by_alpha", "alpha", "bias", "V bias by alpha"), ("by_alpha", "alpha", "b_err", "B err by alpha")]:
        p(f"\n## {title}\n")
        for c in ["g33u", "g93u", "c8u", "c16u", "c32u", "c16u_cap1", "rt1u"]:
            vals, w = binned(stats, c, group, key, frac)
            p(f"- {c}: " + " ".join(f"{x:+.3f}" if abs(x) < 1 else f"{x:.1f}" for x in vals))
        p("- pixel fraction: " + " ".join(f"{x:.3f}" for x in w))

    p("\n## unoccluded pixels (V_ref >= 0.995, pooled over views) by angle N-V: sigma_B / converged error, degrees\n")
    edges = [0, 30, 50, 65, 80, 90.1]
    cols = ["g33u", "g93u", "g33c", "g33u_vt", "c16u", "c16c", "c16cc", "rt1u"]
    acc = {c: np.zeros((len(edges) - 1, 3)) for c in cols}
    for s_, v in VIEWS:
        z = np.load(os.path.join(STATS, f"{s_}_{v}.npz"))
        open_px = z["valid"] & (z["ref_cos"][..., 3] >= 0.995)
        alpha = z["alpha"].astype(np.float32)
        for c in cols:
            sig = z[c + ".sig_b"].astype(np.float32); err = z[c + ".err_b"].astype(np.float32)
            for i in range(len(edges) - 1):
                m = open_px & (alpha >= edges[i]) & (alpha < edges[i + 1])
                acc[c][i] += [float((sig[m] ** 2).sum()), float(err[m].sum()), int(m.sum())]
    p("| config | " + " | ".join(f"{edges[i]:g}-{min(edges[i + 1], 90):g}" for i in range(len(edges) - 1)) + " |")
    p("|---|" + "---|" * (len(edges) - 1))
    for c in cols:
        p(f"| {c} | " + " | ".join(f"{(a[0] / a[2]) ** 0.5:.1f} / {a[1] / a[2]:.1f}" for a in acc[c]) + " |")
    p("- pixel share of all pixels: " + " ".join(f"{a[2] / (len(VIEWS) * 1920 * 1080):.3f}" for a in acc[cols[0]]))

    p("\n## unfiltered (built-in spatial filter off), bistro / dining_room\n")
    d = stats[("bistro", "dining_room")]["configs"]
    for a, b in [("c16u", "c16u_nofilter"), ("c16c", "c16c_nofilter"), ("c32u", "c32u_nofilter"), ("c16u_r32", "c16u_r32_nofilter")]:
        if b in d:
            p(f"- {a}: sigma_V {d[a]['v']['sigma']:.3f} -> raw {d[b]['v']['sigma']:.3f}; sigma_B {d[a]['b']['sigma']:.1f} -> raw "
              f"{d[b]['b']['sigma']:.1f}; 8f raw {d[b]['b']['sigma_block']:.1f}; blur5 raw {d[b]['b']['sigma_blur']:.1f}")

    p("\n## perf (median of passes, ms) per scene\n")
    p(f"sizes: {sizes}\n")
    p("| config | " + " | ".join(f"{s} {h}" for h in HEIGHTS for s in SCENES) + " | max spread |")
    p("|---|" + "---|" * (len(HEIGHTS) * len(SCENES) + 1))
    for c in perf:
        have = [(h, s) for h in HEIGHTS for s in SCENES if s in perf[c].get(h, {})]
        cells = [f"{perf[c][h][s]:.3f}" if (h, s) in have else "-" for h in HEIGHTS for s in SCENES]
        worst = max(spread[c][h][s] for h, s in have)
        p(f"| {LABELS.get(c, c)} `{c}` | " + " | ".join(cells) + f" | {worst * 100:.0f}% |")

    path = os.path.join(OUT, "tables.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("saved", os.path.relpath(path, ROOT))


# ----------------------------------------------------------------------------------------------------------------------
# charts

def chart_calibration(stats):
    """Visibility bias against the reference visibility: where each technique is too bright / too dark."""
    series = [("g33u", C_GTAO, False), ("c16u", C_CORTAO, False), ("c8u", C_CORTAO, True), ("rt1u", C_RTAO, False)]
    fig, (ax, ax2) = mc.figure(8.0, 5.4, nrows=2, sharex=True, height_ratios=[3.4, 1])
    mc.title(ax, "Visibility bias vs. reference visibility",
             "8 views, pixel-weighted; 32-frame mean − reference (> 0 = too bright, missing occlusion)")
    centers = (np.arange(10) + 0.5) / 10
    share = None
    for cfg, col, dashed in series:
        vals, share = binned(stats, cfg, "by_vref", "bias", "vref")
        mc.line(ax, centers, vals, col, LABELS[cfg], dashed)
    mc.zero_line(ax)
    ax.set_ylim(-0.03, 0.45)
    ax.set_ylabel("Visibility bias")
    ax.yaxis.set_major_formatter("{x:+.2f}")
    ax.legend(ncols=2, loc="upper right", handlelength=3.2)
    # pixel share per bin: its own small panel on the same x (not a second scale on the plot above)
    mc.bars(ax2, centers, share * 100, 0.082, mc.NEUTRAL, fmt="{:.0f}%")
    ax2.set_ylim(0, 52)
    ax2.set_yticks([0, 25, 50], ["0%", "25%", "50%"])
    ax2.set_ylabel("Pixel share")
    ax2.set_xlabel(r"Reference visibility $V_\mathrm{ref}$ (RTAO, 1024 spp)")
    ax2.set_xlim(0, 1)
    ax2.set_xticks(np.arange(11) / 10)
    mc.save(fig, os.path.join(DOC_IMG, "chart_calibration.svg"))


def chart_depth(stats):
    """Visibility bias by view distance: the 0.2 screen-height cap acts below about 2.2 m."""
    groups = ["< 1 m", "1–2 m", "2–4 m", "4–8 m", "8–16 m", "> 16 m"]
    series = [("GTAO 3×3", C_GTAO, "g33u"), ("CORTAO 16 (default cap 0.2)", C_CORTAO, "c16u"),
              ("CORTAO 16 (cap 1.0, reference only)", C_4TH, "c16u_cap1")]
    fig, ax = mc.figure(8.0, 3.9)
    mc.title(ax, "Visibility bias vs. view distance", "8 views, pixel-weighted; R = 0.5 m (> 0 = too bright)")
    x = np.arange(len(groups))
    width = 0.27
    share = None
    for i, (name, col, cfg) in enumerate(series):
        vals, share = binned(stats, cfg, "by_depth", "bias", "depth")
        mc.bars(ax, x + (i - 1) * width, vals, width, col, name, fmt="{:.3f}", fontsize=7.5)
    mc.zero_line(ax)
    ax.set_ylim(0, 0.092)
    ax.set_yticks(np.arange(5) * 0.02)
    ax.yaxis.set_major_formatter("{x:+.2f}")
    ax.set_ylabel("Visibility bias")
    ax.set_xticks(x, [f"{g}\n{w * 100:.0f}% of pixels" for g, w in zip(groups, share)])
    ax.set_xlabel("View distance (view-space z)")
    ax.legend(ncols=3, loc="upper center")
    mc.save(fig, os.path.join(DOC_IMG, "chart_depth.svg"))


def chart_noise(stats):
    """Single-frame temporal noise of visibility and of the bent normal, per configuration."""
    cfgs = ["g22u", "g32u", "g33u", "g63u", "g93u", "g33c", "c8u", "c16u", "c32u", "c16u_r32", "c16c", "rt1u"]
    short = {"g22u": "2×2", "g32u": "3×2", "g33u": "3×3", "g63u": "6×3", "g93u": "9×3", "g33c": "3×3\ncos", "c8u": "8", "c16u": "16",
             "c32u": "32", "c16u_r32": "16\n32 rays", "c16c": "16\ncos", "rt1u": "1 spp\n+ denoise"}
    cfgs = [c for c in cfgs if per_view(stats, c, "v.sigma")]
    x = np.arange(len(cfgs))
    fig, axes = mc.figure(8.0, 6.6, nrows=2)
    mc.title(axes[0], "Temporal noise per configuration",
             "Mean of 8 views; bar = single frame, black tick = after averaging 8 frames (white noise: bar / 2.83)")
    panels = [("v.sigma", "v.sigma_block", r"Visibility noise $\sigma_V$", 0.115, "{:.3f}"),
              ("b.sigma", "b.sigma_block", r"Bent normal noise $\sigma_B$ (degrees)", 14.5, "{:.1f}")]
    for ax, (path, path_blk, ylabel, ymax, fmt) in zip(axes, panels):
        vals = [mean(stats, c, path) for c in cfgs]
        blk = [mean(stats, c, path_blk) for c in cfgs]
        mc.bars(ax, x, vals, 0.62, [colour(c) for c in cfgs], fmt=fmt, fontsize=8.5)
        ax.hlines(blk, x - 0.31, x + 0.31, color=mc.TEXT, lw=1.8, zorder=3)
        ax.set_ylim(0, ymax)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, [short[c] for c in cfgs])
        ax.set_xlim(-0.6, len(cfgs) - 0.4)
        groups = []
        for fam, text in (("g", "GTAO (slices × steps)"), ("c", "CORTAO (samples)"), ("r", "RTAO")):
            idx = [i for i, c in enumerate(cfgs) if c[0] == fam]
            groups.append((idx[0] - 0.36, idx[-1] + 0.36, text))
        mc.group_labels(ax, groups, y=-0.24)
    fig.text(0.012, 0.005, "cos = cosine-weighted bent normal, all others uniform-weighted.  16 / 32 rays = 16 samples, 32 rays "
             "(the other CORTAO configurations use 16 rays).", fontsize=8.5, color=mc.TEXT2, ha="left", va="bottom")
    fig.get_layout_engine().set(rect=(0, 0.035, 1, 0.965))
    mc.save(fig, os.path.join(DOC_IMG, "chart_noise.svg"))


def chart_cost(stats, perf):
    """GPU time against (a) ambient-equivalent noise, (b) converged ambient error."""
    lines = [(["g22u", "g32u", "g33u", "g63u", "g93u"], C_GTAO, "GTAO (slices × steps)"), (["c8u", "c16u", "c32u"], C_CORTAO, "CORTAO (samples)")]
    singles = ["c16c", "c16u_r32", "g33c"]
    short = {"g22u": "2×2", "g32u": "3×2", "g33u": "3×3", "g63u": "6×3", "g93u": "9×3", "c8u": "8", "c16u": "16", "c32u": "32",
             "c16c": "16 cos", "c16u_r32": "16 / 32 rays", "g33c": "3×3 cos"}
    # label offsets in points (x, y), horizontal alignment
    off = {"g22u": (0, 8, "center"), "g32u": (0, -15, "center"), "g33u": (7, 6, "left"), "g63u": (0, 8, "center"), "g93u": (0, 8, "center"),
           "c8u": (0, 8, "center"), "c16u": (-3, 8, "center"), "c32u": (0, 8, "center"), "c16c": (0, -15, "center"),
           "c16u_r32": (8, 6, "left"), "g33c": (0, -15, "center")}
    off_panel = [{"g32u": (-5, -14, "right"), "g33c": (3, -15, "right"), "g33u": (8, -14, "left")},     # noise panel
                 {"g33c": (-8, -3, "right")}]                                                           # error panel
    fig, axes = mc.figure(8.0, 6.6, nrows=2, sharex=True)
    mc.title(axes[0], "Cost vs. noise and vs. converged error",
             "1920×1080, RTX 5090; GPU time of the whole AO technique, median of 3 scenes; lower left is better")
    panels = [("ambient.both.sigma", r"Single-frame ambient noise $\sigma_A$", 0.08),
              ("ambient.both.mae", r"Converged ambient error $\mathrm{MAE}_A$", 0.07)]
    fig.get_layout_engine().set(hspace=0.14)
    for ax, (path, ylabel, ymax), off_here in zip(axes, panels, off_panel):
        for cfgs, col, name in lines:
            mc.line(ax, [ms(perf, c) for c in cfgs], [mean(stats, c, path) for c in cfgs], col, name)
        for c in [c for c in singles if per_view(stats, c, path) and c in perf]:
            mc.points(ax, [ms(perf, c)], [mean(stats, c, path)], colour(c))
        for c in [c for cfgs, _, _ in lines for c in cfgs] + singles:
            dx, dy, ha = off_here.get(c, off[c])
            ax.annotate(short[c], (ms(perf, c), mean(stats, c, path)), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=9)
        rt = mean(stats, "rt1u", path)
        lo, hi = perf["rt1u"][1080]["bistro"], perf["rt1u"][1080]["san_miguel"]
        ax.axhline(rt, color=C_RTAO, lw=2, ls=(0, (4, 2.5)), label="RTAO 1 spp + denoise", zorder=2)
        ax.annotate(f"RTAO 1 spp + denoise: {rt:.3f}  (off the time axis: {lo:.2f}–{hi:.2f} ms, scene dependent)",
                    (0.335, rt), xytext=(0, 5), textcoords="offset points", ha="right", fontsize=9)
        ax.set_ylim(0, ymax)
        ax.set_xlim(0.09, 0.34)
        ax.set_ylabel(ylabel)
        ax.yaxis.set_major_formatter("{x:.2f}")
    axes[0].legend(ncols=3, loc="upper right")
    axes[1].set_xlabel("GPU time (ms)")
    axes[1].xaxis.set_major_formatter("{x:.2f}")
    mc.save(fig, os.path.join(DOC_IMG, "chart_cost.svg"))


def charts():
    stats = load_stats()
    perf, _, _ = load_perf()
    chart_calibration(stats)
    chart_depth(stats)
    chart_noise(stats)
    chart_cost(stats, perf)


# ----------------------------------------------------------------------------------------------------------------------
# image montages from the per-pixel maps

RAMP = np.array([[0xff, 0xff, 0xff], [0xcc, 0xe3, 0xfd], [0x84, 0xb9, 0xf3], [0x33, 0x8c, 0xed], [0x1b, 0x64, 0xbe], [0x0e, 0x3d, 0x7e],
                 [0x06, 0x1c, 0x40]], np.float32)


def sequential(x, rng):
    """Magnitude -> one-hue ramp, white (0) to dark blue (rng)."""
    t = np.clip(np.nan_to_num(x.astype(np.float32)) / rng, 0.0, 1.0) * (len(RAMP) - 1)
    i = np.minimum(t.astype(np.int32), len(RAMP) - 2)
    f = (t - i)[..., None]
    return Image.fromarray((RAMP[i] * (1 - f) + RAMP[i + 1] * f + 0.5).astype(np.uint8))


def gray(v):
    return Image.fromarray(np.clip(np.nan_to_num(v.astype(np.float32)) * 255 + 0.5, 0, 255).astype(np.uint8)).convert("RGB")


def colourbar(width, kind, rng, unit):
    bar = Image.new("RGB", (width, 34), (255, 255, 255))
    w = 360
    t = np.linspace(-1 if kind == "div" else 0, 1, w)[None, :].repeat(12, 0)
    strip = diverging(t * rng, rng) if kind == "div" else sequential(t * rng, rng)
    x0 = (width - w) // 2
    bar.paste(strip, (x0, 4))
    d = ImageDraw.Draw(bar)
    d.rectangle([x0 - 1, 3, x0 + w, 16], outline=(160, 160, 160))
    f = font(13)
    left = f"−{rng:g} (too dark)" if kind == "div" else "0"
    right = f"+{rng:g} (too bright){unit}" if kind == "div" else f"≥ {rng:g}{unit}"
    d.text((x0 - 8 - d.textlength(left, font=f), 1), left, font=f, fill=(40, 40, 40))
    d.text((x0 + w + 8, 1), right, font=f, fill=(40, 40, 40))
    return bar


def stack(rows, bars):
    w = max(r.size[0] for r in rows)
    parts = rows + bars
    out = Image.new("RGB", (w, sum(p.size[1] for p in parts) + 6 * (len(parts) - 1)), (255, 255, 255))
    y = 0
    for p in parts:
        out.paste(p, ((w - p.size[0]) // 2, y)); y += p.size[1] + 6
    return out


def save_img(img, name):
    os.makedirs(DOC_IMG, exist_ok=True)
    path = os.path.join(DOC_IMG, name)
    img.save(path, quality=88, optimize=True, progressive=True)
    print("saved", os.path.relpath(path, ROOT), img.size)


def maps_bias(views, W=470):
    """Converged visibility error (32-frame mean - reference) per view: reference | GTAO | CORTAO | CORTAO cap 1.0."""
    stats = load_stats()
    rows = []
    for scene, view in views:
        z = np.load(os.path.join(STATS, f"{scene}_{view}.npz"))
        ref = z["ref_cos"][..., 3].astype(np.float32)
        valid = z["valid"]
        tiles = [label(fit(gray(np.where(valid, ref, 1.0)), W), f"{scene} / {view}: reference visibility")]
        for cfg in ("g33u", "c16u", "c16u_cap1"):
            d = np.where(valid, z[f"{cfg}.mean_v"].astype(np.float32) - ref, 0.0)
            st = stats[(scene, view)]["configs"][cfg]["v"]
            tiles.append(label(fit(diverging(d, 0.3), W), f"{LABELS[cfg]}   bias {st['bias']:+.3f}   MAE {st['mae_converged']:.3f}"))
        rows.append(grid(tiles, 4))
    save_img(stack(rows, [colourbar(rows[0].size[0], "div", 0.3, "")]), "maps_visibility_bias.jpg")


def maps_bent(views, W=470):
    """Bent normal: temporal sigma maps (top) and converged angular error maps (bottom)."""
    stats = load_stats()
    cfgs = ["g33u", "c16u", "c16c", "c16u_r32"]
    rows_sigma, rows_err = [], []
    for scene, view in views:
        z = np.load(os.path.join(STATS, f"{scene}_{view}.npz"))
        valid = z["valid"]
        have = [c for c in cfgs if f"{c}.sig_b" in z.files]
        ts, te = [], []
        for cfg in have:
            st = stats[(scene, view)]["configs"][cfg]["b"]
            ts.append(label(fit(sequential(np.where(valid, z[f"{cfg}.sig_b"], 0), 25.0), W), f"{LABELS[cfg]}   noise σB {st['sigma']:.1f}°"))
            te.append(label(fit(sequential(np.where(valid, z[f"{cfg}.err_b"], 0), 25.0), W), f"{LABELS[cfg]}   bent normal error {st['err_converged']:.1f}°"))
        rows_sigma.append(grid(ts, len(have))); rows_err.append(grid(te, len(have)))
    bar = [colourbar(rows_sigma[0].size[0], "seq", 25, "°")]
    save_img(stack(rows_sigma, bar), "maps_bent_noise.jpg")
    save_img(stack(rows_err, bar), "maps_bent_error.jpg")


def maps():
    maps_bias([("bistro", "bar_counter"), ("san_miguel", "grazing_legs"), ("san_miguel", "canopy")])
    maps_bent([("bistro", "dining_room"), ("san_miguel", "dining_trees")])


if __name__ == "__main__":
    for t in sys.argv[1:] or ["tables", "charts", "maps"]:
        globals()[t]()

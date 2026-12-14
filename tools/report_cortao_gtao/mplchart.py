"""Shared matplotlib style for the report charts (docs/cortao_vs_xegtao_report.md, docs/cortao_bias_perf_report.md).

Static SVG, English labels. Colour follows the technique, in the fixed order of the dataviz reference palette:
blue = XeGTAO / GTAO, orange = CORTAO, aqua = third series (RTAO, CORTAO refCap), yellow = fourth. The light tints are the
same hues for a paired state (e.g. single frame next to converged). Orange and aqua are below 3:1 against white, so every
series is also named in a legend or directly, and the numbers are in the report's tables.
"""
import logging
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import transforms  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # fallback fonts have no semibold weight

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
BLUE_LIGHT, ORANGE_LIGHT = "#9dc8f7", "#f9b896"
NEUTRAL = "#9aa3ad"
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#bdbdbd"

plt.rcParams.update({
    "font.family": ["Segoe UI", "Arial", "DejaVu Sans"],
    "font.size": 9.5,
    "mathtext.fontset": "dejavusans",
    "text.color": TEXT,
    "axes.labelcolor": TEXT2,
    "axes.labelsize": 9.5,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.axisbelow": True,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.pad": 5,
    "legend.frameon": False,
    "legend.fontsize": 9.5,
    "legend.handlelength": 1.6,
    "legend.columnspacing": 1.6,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "svg.fonttype": "path",
    "figure.dpi": 100,
})


def figure(width, height, nrows=1, ncols=1, **kwargs):
    """Size in inches (96 px each when the SVG is shown at its natural size)."""
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), layout="constrained", **kwargs)
    fig.get_layout_engine().set(h_pad=0.10, w_pad=0.10, hspace=0.06)
    return fig, axes


def title(ax, text, sub=None):
    """Left-aligned title (and optional subtitle) above the top axes."""
    if sub:
        ax.set_title(sub, loc="left", fontsize=9.5, color=TEXT2, pad=8)
    ax.annotate(text, xy=(0, 1), xycoords="axes fraction", xytext=(0, 26 if sub else 10), textcoords="offset points",
                fontsize=12.5, fontweight="semibold", ha="left", va="bottom", annotation_clip=False)


def line(ax, x, y, color, label=None, dashed=False, **kwargs):
    return ax.plot(x, y, color=color, lw=2, ls=(0, (4, 2.5)) if dashed else "-", marker="o", ms=7, mec="white", mew=1.6,
                   label=label, solid_capstyle="round", clip_on=False, zorder=3, **kwargs)


def points(ax, x, y, color, size=7, **kwargs):
    return ax.plot(x, y, color=color, ls="none", marker="o", ms=size, mec="white", mew=1.6, clip_on=False, zorder=4, **kwargs)


def bars(ax, x, heights, width, color, label=None, fmt=None, fontsize=8, **kwargs):
    """Bars with a 1.5 px white gap between neighbours; fmt adds the value on top of every bar."""
    cont = ax.bar(x, heights, width, color=color, label=label, edgecolor="white", linewidth=1.5, zorder=2, **kwargs)
    if fmt:
        ax.bar_label(cont, labels=[fmt.format(h) for h in heights], padding=2, fontsize=fontsize, color=TEXT2)
    return cont


def zero_line(ax):
    ax.axhline(0, color="#8a8a8a", lw=0.9, zorder=2.5)


def group_labels(ax, groups, y=-0.17):
    """Category brackets under the x axis: groups = [(first x, last x, text)] in data coordinates."""
    trans = transforms.blended_transform_factory(ax.transData, ax.transAxes)
    for x0, x1, text in groups:
        ax.plot([x0, x1], [y + 0.045, y + 0.045], color=AXIS, lw=0.8, transform=trans, clip_on=False)
        ax.text((x0 + x1) / 2, y, text, transform=trans, ha="center", va="top", fontsize=9.5, color=TEXT)


def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)

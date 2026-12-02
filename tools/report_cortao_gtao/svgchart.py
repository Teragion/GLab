"""Tiny static SVG chart writer for the report (no matplotlib in this environment).

Palette: categorical slots 1-3 of the dataviz reference palette (blue, orange, aqua), validated all-pairs.
Charts are embedded as <img> in Markdown, so hover is limited to native <title> tooltips on every mark.
"""
import html
import math

C_XE = "#257de0"     # XeGTAO
C_CO = "#f47230"     # CORTAO
C_C3 = "#00b894"     # third series (CORTAO refCap / variants)
C_GRAY = "#8a8a8a"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"


class Svg:
    def __init__(self, w, h, title=None):
        self.w, self.h = w, h
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
                      f'font-family="Segoe UI, Microsoft YaHei, sans-serif" font-size="12">',
                      f'<rect width="{w}" height="{h}" fill="#ffffff"/>']
        if title:
            self.text(16, 24, title, size=15, weight=600)

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=12, fill=TEXT, anchor="start", weight=400, rotate=None):
        tr = f' transform="rotate({rotate} {x} {y})"' if rotate else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
                 f'font-weight="{weight}"{tr}>{html.escape(s)}</text>')

    def line(self, x0, y0, x1, y1, stroke=GRID, width=1, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{stroke}" stroke-width="{width}"{d}/>')

    def polyline(self, pts, stroke, width=2, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.add(f'<polyline points="{p}" fill="none" stroke="{stroke}" stroke-width="{width}" stroke-linejoin="round"{d}/>')

    def circle(self, x, y, r, fill, tip=None, ring="#ffffff"):
        t = f"<title>{html.escape(tip)}</title>" if tip else ""
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{ring}" stroke-width="2">{t}</circle>')

    def rect(self, x, y, w, h, fill, tip=None, rx=0):
        t = f"<title>{html.escape(tip)}</title>" if tip else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{max(h, 0):.1f}" rx="{rx}" fill="{fill}">{t}</rect>')

    def legend(self, x, y, items):
        for i, (label, color) in enumerate(items):
            xx = x + i * 150
            self.add(f'<rect x="{xx}" y="{y - 9}" width="14" height="10" rx="2" fill="{color}"/>')
            self.text(xx + 20, y, label, fill=TEXT)

    def save(self, path):
        self.parts.append("</svg>")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.parts))
        print("saved", path)


def nice_ticks(lo, hi, n=5):
    span = hi - lo
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    t = math.ceil(lo / step) * step
    out = []
    while t <= hi + 1e-9:
        out.append(round(t, 10))
        t += step
    return out


class Axes:
    """Linear (or log-x) plot area with recessive grid."""

    def __init__(self, svg, x0, y0, x1, y1, xr, yr, xlabel, ylabel, logx=False, xfmt="{:g}", yfmt="{:g}", xticks=None):
        self.s, self.x0, self.y0, self.x1, self.y1 = svg, x0, y0, x1, y1
        self.xr, self.yr, self.logx = xr, yr, logx
        for t in nice_ticks(*yr):
            y = self.Y(t)
            svg.line(x0, y, x1, y)
            svg.text(x0 - 6, y + 4, yfmt.format(t), fill=TEXT2, anchor="end", size=11)
        for t in (xticks if xticks is not None else nice_ticks(*xr)):
            x = self.X(t)
            svg.line(x, y0, x, y1, stroke="#f0f0f0")
            svg.text(x, y1 + 16, xfmt.format(t), fill=TEXT2, anchor="middle", size=11)
        svg.line(x0, y1, x1, y1, stroke="#bdbdbd")
        svg.text((x0 + x1) / 2, y1 + 34, xlabel, fill=TEXT2, anchor="middle")
        svg.text(x0 - 44, (y0 + y1) / 2, ylabel, fill=TEXT2, anchor="middle", rotate=-90)

    def X(self, v):
        a, b = self.xr
        if self.logx:
            return self.x0 + (self.x1 - self.x0) * (math.log(v) - math.log(a)) / (math.log(b) - math.log(a))
        return self.x0 + (self.x1 - self.x0) * (v - a) / (b - a)

    def Y(self, v):
        a, b = self.yr
        return self.y1 - (self.y1 - self.y0) * (v - a) / (b - a)

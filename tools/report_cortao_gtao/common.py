"""Shared helpers for the CORTAO vs XeGTAO report scripts (image IO, metrics.csv lookup, montages, colour maps)."""
import csv
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "out", "report")
DOC_IMG = os.path.join(ROOT, "docs", "images", "cortao_vs_xegtao")

_FONT_CANDIDATES = [r"C:\Windows\Fonts\msyh.ttc", os.path.join(ROOT, "media", "fonts", "DroidSans", "DroidSans.ttf")]


def font(size):
    for f in _FONT_CANDIDATES:
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def load_rgb(path):
    return Image.open(path).convert("RGB")


def load_v(path):
    """Visibility view (view 1): linear 0..255 in every channel."""
    return np.asarray(load_rgb(path), dtype=np.float32)[..., 0] / 255.0


def load_lum(path):
    a = np.asarray(load_rgb(path), dtype=np.float32) / 255.0
    return a @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def read_metrics(batch):
    """Rows of out/report/<batch>/metrics.csv keyed by run name (run + variant)."""
    path = os.path.join(OUT, batch, "metrics.csv")
    rows = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["slot"] != "A":
                continue
            for k in ("v_bias", "v_mae", "v_rmse", "bent_angle_deg", "gpu_ms", "mean_v_test", "mean_v_ref"):
                r[k] = float(r[k])
            r["path"] = os.path.join(OUT, batch, r["files"])
            rows[r["name"]] = r
    return rows


def image_of(row, view="visibility"):
    return row["path"] + "_" + view + ".png"


def to_img(v):
    return Image.fromarray(np.clip(v * 255.0 + 0.5, 0, 255).astype(np.uint8)).convert("RGB")


def diverging(d, rng=0.3):
    """Signed difference -> RGB: blue = darker than reference (over-occlusion), red = brighter (missing occlusion)."""
    t = np.clip(d / rng, -1.0, 1.0)
    r = np.where(t > 0, 1.0, 1.0 + t)
    g = 1.0 - np.abs(t)
    b = np.where(t < 0, 1.0, 1.0 - t)
    rgb = np.stack([r, g, b], -1)
    return Image.fromarray((rgb * 255 + 0.5).astype(np.uint8))


def heat(x, rng):
    """Unsigned magnitude -> black-red-yellow-white."""
    t = np.clip(x / rng, 0.0, 1.0)
    r = np.clip(3 * t, 0, 1)
    g = np.clip(3 * t - 1, 0, 1)
    b = np.clip(3 * t - 2, 0, 1)
    return Image.fromarray((np.stack([r, g, b], -1) * 255 + 0.5).astype(np.uint8))


def crop(img, box):
    """box = normalized (x0, y0, x1, y1)."""
    w, h = img.size
    return img.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))


def label(img, text, size=None, bar=None):
    size = size or max(14, img.size[1] // 22)
    bar = bar or int(size * 1.6)
    out = Image.new("RGB", (img.size[0], img.size[1] + bar), (24, 24, 24))
    out.paste(img, (0, bar))
    d = ImageDraw.Draw(out)
    f, fs = font(size), size
    while fs > 10 and d.textlength(text, font=f) > img.size[0] - 14:   # long titles: shrink to fit the tile
        fs -= 1
        f = font(fs)
    d.text((8, (bar - fs) // 2 - 1), text, font=f, fill=(240, 240, 240))
    return out


def grid(tiles, cols, pad=4, bg=(255, 255, 255)):
    rows = (len(tiles) + cols - 1) // cols
    w = max(t.size[0] for t in tiles)
    h = max(t.size[1] for t in tiles)
    out = Image.new("RGB", (cols * w + (cols - 1) * pad, rows * h + (rows - 1) * pad), bg)
    for i, t in enumerate(tiles):
        out.paste(t, ((i % cols) * (w + pad), (i // cols) * (h + pad)))
    return out


def fit(img, width):
    if img.size[0] == width:
        return img
    return img.resize((width, round(img.size[1] * width / img.size[0])), Image.LANCZOS)


def save(img, name, quality=88):
    os.makedirs(DOC_IMG, exist_ok=True)
    path = os.path.join(DOC_IMG, name)
    if name.endswith(".jpg"):
        img.save(path, quality=quality, optimize=True, progressive=True)
    else:
        img.save(path, optimize=True)
    print("saved", os.path.relpath(path, ROOT), img.size)
    return path


def box_blur(a, r):
    """Separable box blur with radius r (edge clamped)."""
    if r <= 0:
        return a
    k = 2 * r + 1
    p = np.pad(a, ((r, r), (r, r)), mode="edge")
    c = np.cumsum(np.pad(p, ((1, 0), (0, 0))), axis=0)
    a1 = (c[k:] - c[:-k]) / k
    c = np.cumsum(np.pad(a1, ((0, 0), (1, 0))), axis=1)
    return (c[:, k:] - c[:, :-k]) / k

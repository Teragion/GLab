"""Raw AO_BentNormal dumps written by batch plans with "dumpFrames" (see DumpRgba16fTexture in src/AoLab.cpp)."""
import csv
import os

import numpy as np


def load(path):
    """-> float32 array (h, w, 4): xyz = world-space bent normal, w = visibility (or packed G-buffer data)."""
    with open(path, "rb") as f:
        raw = f.read()
    assert raw[:4] == b"AOBN", path
    w, h = (int(v) for v in np.frombuffer(raw, np.uint32, 2, 4))
    return np.frombuffer(raw, np.float16, w * h * 4, 12).reshape(h, w, 4).astype(np.float32)


def runs(batch_dir):
    """runs.csv rows of a batch keyed by run name ("<run>_<variant>")."""
    rows = {}
    with open(os.path.join(batch_dir, "runs.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["gpu_ms"] = float(r["gpu_ms"])
            r["dump_frames"] = int(r["dump_frames"])
            r["prefix"] = os.path.join(batch_dir, r["files"])
            rows[r["name"]] = r
    return rows


def frames(row, count=None):
    n = row["dump_frames"] if count is None else min(count, row["dump_frames"])
    return [load(f"{row['prefix']}_f{i:03d}.aobn") for i in range(n)]


def angle_deg(a, b):
    """Angle between unit vector fields, atan2 form (accurate near 0)."""
    c = np.cross(a, b)
    return np.degrees(np.arctan2(np.linalg.norm(c, axis=-1), (a * b).sum(-1)))

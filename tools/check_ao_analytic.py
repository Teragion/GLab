#!/usr/bin/env python3
"""Compare an AO Lab visibility screenshot (view 1) of the analytic scene with the closed-form visibility.

Run AO Lab on media/ao_test_analytic/ao_test_analytic.gltf with -noTaa -radius 0.5 -view 1 and the camera of the test
(the -camera line printed by make_ao_analytic_scene.py, or -camPreset <test index + 2>), then:

    python tools/check_ao_analytic.py <test name> <screenshot.bmp> [--step N] [--label TEXT] [--csv FILE]

Every sampled pixel gets a primary ray through the analytic geometry, using Donut's camera conventions (vertical FOV
60 deg, right = cross(dir, up)). Pixels whose 4-neighbours hit a different surface (silhouettes) and surfaces without
an analytic value are skipped. View 1 shows visibility linearly (0..255).
"""

import argparse
import math
import sys
from pathlib import Path

from PIL import Image

import ao_analytic as A

VERTICAL_FOV_DEG = 60.0


def sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
def norm(a):
    l = math.sqrt(dot(a, a))
    return (a[0] / l, a[1] / l, a[2] / l)


class Camera:
    def __init__(self, pos, target, width, height):
        self.pos = pos
        self.forward = norm(sub(target, pos))
        self.right = norm(cross(self.forward, (0.0, 1.0, 0.0)))
        self.up = norm(cross(self.right, self.forward))
        self.tan_y = math.tan(math.radians(VERTICAL_FOV_DEG) * 0.5)
        self.tan_x = self.tan_y * width / height
        self.width, self.height = width, height

    def ray(self, px, py):
        nx = 2.0 * (px + 0.5) / self.width - 1.0
        ny = 1.0 - 2.0 * (py + 0.5) / self.height
        f, r, u = self.forward, self.right, self.up
        d = tuple(f[i] + nx * self.tan_x * r[i] + ny * self.tan_y * u[i] for i in range(3))
        return self.pos, norm(d)


def at(o, d, t): return (o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t)


def in_tile(p, cx):
    return abs(p[0] - cx) <= A.TILE_HALF and abs(p[2]) <= A.TILE_HALF


def floor_t(o, d):
    if abs(d[1]) < 1e-9:
        return None
    t = -o[1] / d[1]
    return t if t > 0 else None


def sphere_roots(o, d, c, r):
    oc = sub(o, c)
    b = dot(oc, d)
    disc = b * b - (dot(oc, oc) - r * r)
    if disc < 0:
        return []
    s = math.sqrt(disc)
    return [-b - s, -b + s]


def trace(test_index, o, d):
    """Returns (surface id, analytic V or None, profile coordinate) for the nearest hit on the test's tile."""
    t = A.TESTS[test_index]
    cx = A.tile_center_x(test_index)
    tf = floor_t(o, d)
    pf = at(o, d, tf) if tf is not None else None

    if t["kind"] == "bowl":
        center_y, opening = A.bowl_geometry(t["theta_deg"])
        if pf is None:
            return None, None, 0.0
        if math.hypot(pf[0] - cx, pf[2]) < opening:
            hits = [tt for tt in sphere_roots(o, d, (cx, center_y, 0.0), A.BOWL_RADIUS)
                    if tt > tf - 1e-6 and at(o, d, tt)[1] < 0.0]
            if not hits:
                return None, None, 0.0
            return "bowl", A.v_bowl(t["theta_deg"]), 0.0
        return ("floor", None, 0.0) if in_tile(pf, cx) else (None, None, 0.0)

    if t["kind"] == "sphere":
        roots = [tt for tt in sphere_roots(o, d, (cx, A.SPHERE_RADIUS, 0.0), A.SPHERE_RADIUS) if tt > 0]
        if roots and (tf is None or roots[0] < tf):
            return "sphere", None, 0.0
        if pf is None or not in_tile(pf, cx):
            return None, None, 0.0
        rho = math.hypot(pf[0] - cx, pf[2])
        return "floor", A.v_sphere_floor(rho), rho

    if t["kind"] == "disk":
        if abs(d[1]) > 1e-9:
            td = (A.DISK_HEIGHT - o[1]) / d[1]
            if td > 0 and (tf is None or td < tf):
                pd = at(o, d, td)
                if math.hypot(pd[0] - cx, pd[2]) <= A.DISK_RADIUS:
                    return "disk", None, 0.0
        if pf is None or not in_tile(pf, cx):
            return None, None, 0.0
        rho = math.hypot(pf[0] - cx, pf[2])
        return "floor", A.v_disk_floor(rho), rho

    # groove
    alpha = t["alpha_deg"]
    depth, half_width = A.groove_geometry(alpha)
    half = math.radians(alpha) * 0.5
    sh, ch = math.sin(half), math.cos(half)
    crease = (cx, -depth, 0.0)
    best = (float("inf"), None, None, 0.0)
    for name, n, along in (("faceA", (ch, sh, 0.0), (-sh, ch)), ("faceB", (-ch, sh, 0.0), (sh, ch))):
        denom = dot(n, d)
        if abs(denom) < 1e-9:
            continue
        tt = dot(n, sub(crease, o)) / denom
        if tt <= 0 or tt >= best[0]:
            continue
        p = at(o, d, tt)
        u = (p[0] - cx) * along[0] + (p[1] + depth) * along[1]
        if 0.0 <= u <= A.GROOVE_FACE_LENGTH and abs(p[2]) <= A.TILE_HALF:
            best = (tt, name, A.v_groove(alpha, u), u)
    if pf is not None and tf < best[0] and abs(pf[0] - cx) >= half_width and in_tile(pf, cx):
        return "floor", None, 0.0
    return best[1], best[2], best[3]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("test", choices=[t["name"] for t in A.TESTS])
    ap.add_argument("image")
    ap.add_argument("--step", type=int, default=2, help="pixel stride (default 2)")
    ap.add_argument("--label", default="", help="label for the CSV row (e.g. technique and options)")
    ap.add_argument("--csv", help="append a summary row to this CSV file")
    args = ap.parse_args()

    test_index = [t["name"] for t in A.TESTS].index(args.test)
    kind = A.TESTS[test_index]["kind"]
    image = Image.open(args.image).convert("RGB")
    width, height = image.size
    pixels = image.load()
    pos, target = A.camera_preset(test_index)
    cam = Camera(pos, target, width, height)

    bin_width = {"bowl": 1.0, "sphere": 0.05, "disk": 0.02, "groove": 0.05}[kind]
    bins = {}
    n = 0
    sum_err = sum_abs = sum_sq = 0.0
    for py in range(1, height - 1, args.step):
        for px in range(1, width - 1, args.step):
            surface, v_ref, coord = trace(test_index, *cam.ray(px, py))
            if v_ref is None:
                continue
            if any(trace(test_index, *cam.ray(qx, qy))[0] != surface
                   for qx, qy in ((px - 1, py), (px + 1, py), (px, py - 1), (px, py + 1))):
                continue
            v = pixels[px, py][0] / 255.0
            e = v - v_ref
            n += 1
            sum_err += e
            sum_abs += abs(e)
            sum_sq += e * e
            b = bins.setdefault(int(coord / bin_width), [0, 0.0, 0.0])
            b[0] += 1
            b[1] += v_ref
            b[2] += v

    if n == 0:
        print("no pixel with an analytic value: wrong camera or image?", file=sys.stderr)
        return 1

    bias, mae, rmse = sum_err / n, sum_abs / n, math.sqrt(sum_sq / n)
    print(f"{args.test} {args.label}: pixels {n}  bias {bias:+.4f}  MAE {mae:.4f}  RMSE {rmse:.4f}")
    coord_name = {"bowl": "-", "sphere": "rho", "disk": "rho", "groove": "s"}[kind]
    print(f"  {coord_name:>12}  {'pixels':>7}  {'V analytic':>10}  {'V image':>8}  {'bias':>8}")
    for k in sorted(bins):
        cnt, ref, img = bins[k]
        lo = k * bin_width
        rng = "all" if kind == "bowl" else f"{lo:.2f}-{lo + bin_width:.2f}"
        print(f"  {rng:>12}  {cnt:>7}  {ref / cnt:>10.4f}  {img / cnt:>8.4f}  {(img - ref) / cnt:>+8.4f}")

    if args.csv:
        path = Path(args.csv)
        new = not path.exists()
        with path.open("a", encoding="utf-8") as f:
            if new:
                f.write("test,label,pixels,bias,mae,rmse\n")
            f.write(f"{args.test},{args.label},{n},{bias:.5f},{mae:.5f},{rmse:.5f}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

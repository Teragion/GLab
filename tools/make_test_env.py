"""Generates media/env/aolab_test_env.hdr: a synthetic latlong HDR environment for AO Lab (no external assets).

Layout follows Donut's latlong convention (environment_map_ps.hlsl):
    u = azimuth / (2*pi) - 0.25,  v = 0.5 - elevation / pi,  azimuth = atan2(z, x), +Y up.
Content is chosen so rotation and color are easy to see in diffuse and specular IBL:
    - sky gradient (blue zenith, pale horizon), dim brown ground
    - warm bright "window" around azimuth 0 (+X), elevation 10..45 deg
    - cool blue panel around azimuth 180 (-X), elevation 5..35 deg
    - green strip around azimuth 90 (+Z), elevation 0..15 deg

Radiance is scaled by SCALE = 0.1 to sit at the level of Donut's procedural sky (SkyParameters::brightness = 0.1),
so switching between the two sources does not make auto-exposure jump and the sun (irradiance 1) stays dominant.

Usage: python tools/make_test_env.py [width]   (default 512 x 256, uncompressed Radiance RGBE)
"""
import math
import struct
import sys
from pathlib import Path


SCALE = 0.1


def radiance(azimuth_deg, elevation_deg):
    return [c * SCALE for c in radiance_unscaled(azimuth_deg, elevation_deg)]


def radiance_unscaled(azimuth_deg, elevation_deg):
    az = (azimuth_deg + 180.0) % 360.0 - 180.0   # [-180, 180)
    el = elevation_deg

    if el < 0:
        t = min(1.0, -el / 30.0)
        base = [0.30 * (1 - 0.3 * t), 0.24 * (1 - 0.3 * t), 0.18 * (1 - 0.3 * t)]
    else:
        t = el / 90.0
        zenith, horizon = (0.20, 0.40, 0.90), (0.75, 0.82, 0.95)
        base = [horizon[i] + (zenith[i] - horizon[i]) * math.sqrt(t) for i in range(3)]

    def in_box(az_center, half_width, el_lo, el_hi):
        d = (az - az_center + 180.0) % 360.0 - 180.0
        return abs(d) <= half_width and el_lo <= el <= el_hi

    if in_box(0.0, 20.0, 10.0, 45.0):
        return [12.0, 9.0, 6.0]
    if in_box(180.0, 25.0, 5.0, 35.0):
        return [1.5, 2.5, 6.0]
    if in_box(90.0, 10.0, 0.0, 15.0):
        return [0.5, 3.0, 0.5]
    return base


def to_rgbe(rgb):
    m = max(rgb)
    if m < 1e-32:
        return bytes((0, 0, 0, 0))
    mantissa, exponent = math.frexp(m)
    scale = mantissa * 256.0 / m
    return bytes((int(rgb[0] * scale), int(rgb[1] * scale), int(rgb[2] * scale), exponent + 128))


def main():
    width = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    height = width // 2
    out = Path(__file__).resolve().parent.parent / "media" / "env" / "aolab_test_env.hdr"
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for y in range(height):
        v = (y + 0.5) / height
        elevation = math.degrees((0.5 - v) * math.pi)
        row = bytearray()
        for x in range(width):
            u = (x + 0.5) / width
            azimuth = math.degrees(2.0 * math.pi * (u + 0.25))
            row += to_rgbe(radiance(azimuth, elevation))
        rows.append(bytes(row))

    header = f"#?RADIANCE\n# AO Lab synthetic test environment (tools/make_test_env.py)\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}\n"
    with open(out, "wb") as f:
        f.write(header.encode("ascii"))
        for row in rows:
            f.write(row)   # flat (non-RLE) scanlines
    print(f"wrote {out} ({width} x {height})")


if __name__ == "__main__":
    main()

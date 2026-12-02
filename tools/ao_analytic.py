"""AO Lab analytic test scene: shared definitions for make_ao_analytic_scene.py and check_ao_analytic.py.

Eight 4 x 4 m floor tiles along +X (tile i centered at x = 4 i, z = 0, floor at y = 0, Y up, meters). Every
configuration has a closed-form (or 1D/2D-integral) cosine-weighted visibility V for the hard AO radius R_TEST, and the
tiles are far enough apart (>> R_TEST) not to see each other.

  0-2  spherical bowl, sphere radius BOWL_RADIUS, opening half-angle theta_c = 120 / 90 / 60 deg (rim flush with the
       floor). For a point on the inside of a sphere, the form factor to any part of the sphere equals its area
       fraction, so the whole inner surface has V = (1 - cos theta_c) / 2 = 0.75 / 0.5 / 0.25. All chords are
       <= 2 * BOWL_RADIUS < R_TEST, so the finite radius does not matter.
  3    sphere of radius SPHERE_RADIUS resting on the floor: floor point at distance rho from the contact point,
       V = 1 - r^3 / (rho^2 + r^2)^(3/2) for rho <= R_TEST (rays hit the sphere within distance rho).
  4    zero-thickness double-sided disk (radius DISK_RADIUS) at height DISK_HEIGHT: floor point V = 1 - F, F = form
       factor from a horizontal differential area to a parallel disk (off-axis formula); valid while the whole disk is
       within R_TEST. Below the center V = 1 - a^2 / (a^2 + h^2) = 0.2.
  5-7  V groove with opening angle alpha = 60 / 90 / 120 deg and 1 m faces: point on a face at distance s from the
       crease, V(s) by 2D numerical integration with the finite radius; V -> (1 - cos alpha) / 2 as s -> 0.
"""

import math

R_TEST = 0.5
TILE_SIZE = 4.0
TILE_HALF = TILE_SIZE * 0.5

BOWL_RADIUS = 0.24
SPHERE_RADIUS = 0.25
DISK_RADIUS = 0.3
DISK_HEIGHT = 0.15
GROOVE_FACE_LENGTH = 1.0

TESTS = [
    {"name": "bowl120", "kind": "bowl", "theta_deg": 120.0},
    {"name": "bowl90", "kind": "bowl", "theta_deg": 90.0},
    {"name": "bowl60", "kind": "bowl", "theta_deg": 60.0},
    {"name": "sphere", "kind": "sphere"},
    {"name": "disk", "kind": "disk"},
    {"name": "groove60", "kind": "groove", "alpha_deg": 60.0},
    {"name": "groove90", "kind": "groove", "alpha_deg": 90.0},
    {"name": "groove120", "kind": "groove", "alpha_deg": 120.0},
]


def tile_center_x(index):
    return TILE_SIZE * index


def camera_preset(test_index):
    """(position, target) of the first-person camera for a test. Mirrored in src/AoLab.cpp (InitCameraPresetsForScene)."""
    t = TESTS[test_index]
    cx = tile_center_x(test_index)
    if t["kind"] == "bowl":
        return (cx, 0.75, 0.45), (cx, -0.12, 0.0)
    if t["kind"] == "sphere":
        return (cx + 0.35, 1.0, 0.85), (cx, 0.05, 0.0)
    if t["kind"] == "disk":
        return (cx, 0.10, 0.75), (cx, 0.0, 0.0)
    return (cx, 0.5, 1.4), (cx, -0.45, 0.0)  # groove, looking along -Z


# --- geometry helpers ---------------------------------------------------------------------------------------------

def bowl_geometry(theta_deg):
    """Sphere center height and opening radius for a bowl whose rim (polar angle theta_c from +Y) is at y = 0."""
    theta = math.radians(theta_deg)
    center_y = -BOWL_RADIUS * math.cos(theta)
    opening_radius = BOWL_RADIUS * math.sin(theta)
    return center_y, opening_radius


def groove_geometry(alpha_deg):
    """Crease depth and half width at the rim of a symmetric V groove with faces of GROOVE_FACE_LENGTH."""
    half = math.radians(alpha_deg) * 0.5
    return GROOVE_FACE_LENGTH * math.cos(half), GROOVE_FACE_LENGTH * math.sin(half)


# --- analytic visibility -----------------------------------------------------------------------------------------

def v_bowl(theta_deg):
    return (1.0 - math.cos(math.radians(theta_deg))) * 0.5


def v_sphere_floor(rho):
    """None outside the range where the finite radius has no effect."""
    if rho > R_TEST:
        return None
    r = SPHERE_RADIUS
    return 1.0 - r ** 3 / (rho * rho + r * r) ** 1.5


def disk_rho_max():
    return math.sqrt(R_TEST * R_TEST - DISK_HEIGHT * DISK_HEIGHT) - DISK_RADIUS


def v_disk_floor(rho):
    """Differential horizontal area to a parallel coaxial-plane disk, offset rho from the axis."""
    if rho > disk_rho_max():
        return None
    a, h = DISK_RADIUS, DISK_HEIGHT
    if rho < 1e-6:
        f = a * a / (a * a + h * h)
    else:
        H, Rr = h / rho, a / rho
        Z = 1.0 + H * H + Rr * Rr
        f = 0.5 * (1.0 - (1.0 + H * H - Rr * Rr) / math.sqrt(Z * Z - 4.0 * Rr * Rr))
    return 1.0 - f


_groove_tables = {}


def _groove_visibility(alpha_deg, s, n=240):
    """Cosine-weighted visibility on face A at distance s from the crease, hard radius R_TEST (midpoint quadrature)."""
    alpha = math.radians(alpha_deg)
    # Local frame on face A: z = face normal (into the groove), x = along the face toward the rim.
    nbx, nbz = math.sin(alpha), -math.cos(alpha)  # face B inward normal
    dist = s * math.sin(alpha)                     # distance from the point to the plane of face B
    visible = 0
    for i in range(n):
        u = (i + 0.5) / n
        rad = math.sqrt(u)
        dz = math.sqrt(1.0 - u)
        for j in range(n):
            phi = 2.0 * math.pi * (j + 0.5) / n
            dx = rad * math.cos(phi)
            towards_b = -(dx * nbx + dz * nbz)
            if towards_b > 0.0 and dist < R_TEST * towards_b:
                continue
            visible += 1
    return visible / float(n * n)


def v_groove(alpha_deg, s):
    if s > 0.45 or s < 0.0:
        return None
    table = _groove_tables.get(alpha_deg)
    if table is None:
        step = 0.01
        table = (step, [_groove_visibility(alpha_deg, k * step) for k in range(47)])
        _groove_tables[alpha_deg] = table
    step, values = table
    f = s / step
    k = min(int(f), len(values) - 2)
    w = f - k
    return values[k] * (1.0 - w) + values[k + 1] * w

#!/usr/bin/env python3
"""Generate the AO Lab analytic test scene (media/ao_test_analytic/ao_test_analytic.gltf, git-ignored).

Layout and the closed-form visibility of every configuration: see tools/ao_analytic.py. Check a technique against the
analytic values with tools/check_ao_analytic.py.
"""

import json
import math
import struct
from pathlib import Path

import ao_analytic as A

RING_SEGMENTS = 128     # multiple of 8, so the square tile corners are ring sample directions
BOWL_RINGS = 48
SPHERE_RINGS = 48


class Mesh:
    def __init__(self):
        self.positions, self.normals, self.indices = [], [], []

    def vertex(self, p, n):
        self.positions.append(tuple(p))
        self.normals.append(tuple(n))
        return len(self.positions) - 1

    def tri(self, a, b, c):
        """Adds a triangle, flipping it if needed so that its winding (CCW = front) matches the vertex normals."""
        pa, pb, pc = self.positions[a], self.positions[b], self.positions[c]
        e1 = [pb[i] - pa[i] for i in range(3)]
        e2 = [pc[i] - pa[i] for i in range(3)]
        g = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
        n = [self.normals[a][i] + self.normals[b][i] + self.normals[c][i] for i in range(3)]
        if sum(g[i] * n[i] for i in range(3)) < 0.0:
            b, c = c, b
        self.indices.extend((a, b, c))

    def quad(self, p0, p1, p2, p3, n):
        v = [self.vertex(p, n) for p in (p0, p1, p2, p3)]
        self.tri(v[0], v[1], v[2])
        self.tri(v[0], v[2], v[3])


def square_point(cx, angle):
    """Point on the boundary of the tile square (half size TILE_HALF) in direction angle, in the XZ plane."""
    c, s = math.cos(angle), math.sin(angle)
    k = A.TILE_HALF / max(abs(c), abs(s))
    return (cx + c * k, 0.0, s * k)


def add_floor(mesh, cx):
    h = A.TILE_HALF
    mesh.quad((cx - h, 0, -h), (cx + h, 0, -h), (cx + h, 0, h), (cx - h, 0, h), (0, 1, 0))


def add_floor_with_hole(mesh, cx, hole_radius):
    up = (0.0, 1.0, 0.0)
    for k in range(RING_SEGMENTS):
        a0 = 2.0 * math.pi * k / RING_SEGMENTS
        a1 = 2.0 * math.pi * (k + 1) / RING_SEGMENTS
        i0 = mesh.vertex((cx + hole_radius * math.cos(a0), 0.0, hole_radius * math.sin(a0)), up)
        i1 = mesh.vertex((cx + hole_radius * math.cos(a1), 0.0, hole_radius * math.sin(a1)), up)
        o0 = mesh.vertex(square_point(cx, a0), up)
        o1 = mesh.vertex(square_point(cx, a1), up)
        mesh.tri(i0, o0, o1)
        mesh.tri(i0, o1, i1)


def add_bowl(mesh, cx, theta_deg):
    center_y, opening = A.bowl_geometry(theta_deg)
    add_floor_with_hole(mesh, cx, opening)
    theta0 = math.radians(theta_deg)
    rows = []
    for r in range(BOWL_RINGS + 1):
        theta = theta0 + (math.pi - theta0) * r / BOWL_RINGS   # polar angle from +Y, rim -> bottom
        row = []
        for k in range(RING_SEGMENTS):
            phi = 2.0 * math.pi * k / RING_SEGMENTS
            d = (math.sin(theta) * math.cos(phi), math.cos(theta), math.sin(theta) * math.sin(phi))
            p = (cx + A.BOWL_RADIUS * d[0], center_y + A.BOWL_RADIUS * d[1], A.BOWL_RADIUS * d[2])
            row.append(mesh.vertex(p, (-d[0], -d[1], -d[2])))  # inner surface: normal toward the center
        rows.append(row)
    for r in range(BOWL_RINGS):
        for k in range(RING_SEGMENTS):
            k1 = (k + 1) % RING_SEGMENTS
            a, b, c, d = rows[r][k], rows[r][k1], rows[r + 1][k1], rows[r + 1][k]
            mesh.tri(a, b, c)
            if r + 1 < BOWL_RINGS:
                mesh.tri(a, c, d)


def add_sphere(mesh, cx):
    add_floor(mesh, cx)
    r0 = A.SPHERE_RADIUS
    rows = []
    for r in range(SPHERE_RINGS + 1):
        theta = math.pi * r / SPHERE_RINGS
        row = []
        for k in range(RING_SEGMENTS):
            phi = 2.0 * math.pi * k / RING_SEGMENTS
            d = (math.sin(theta) * math.cos(phi), math.cos(theta), math.sin(theta) * math.sin(phi))
            row.append(mesh.vertex((cx + r0 * d[0], r0 + r0 * d[1], r0 * d[2]), d))
        rows.append(row)
    for r in range(SPHERE_RINGS):
        for k in range(RING_SEGMENTS):
            k1 = (k + 1) % RING_SEGMENTS
            a, b, c, d = rows[r][k], rows[r][k1], rows[r + 1][k1], rows[r + 1][k]
            if r > 0:
                mesh.tri(a, b, c)
            if r + 1 < SPHERE_RINGS:
                mesh.tri(a, c, d)


def add_disk(mesh, cx):
    center = mesh.vertex((cx, A.DISK_HEIGHT, 0.0), (0, 1, 0))
    ring = [mesh.vertex((cx + A.DISK_RADIUS * math.cos(2 * math.pi * k / RING_SEGMENTS), A.DISK_HEIGHT,
                         A.DISK_RADIUS * math.sin(2 * math.pi * k / RING_SEGMENTS)), (0, 1, 0))
            for k in range(RING_SEGMENTS)]
    for k in range(RING_SEGMENTS):
        mesh.tri(center, ring[k], ring[(k + 1) % RING_SEGMENTS])


def add_groove(mesh, cx, alpha_deg):
    depth, half_width = A.groove_geometry(alpha_deg)
    h = A.TILE_HALF
    up = (0, 1, 0)
    mesh.quad((cx - h, 0, -h), (cx - half_width, 0, -h), (cx - half_width, 0, h), (cx - h, 0, h), up)
    mesh.quad((cx + half_width, 0, -h), (cx + h, 0, -h), (cx + h, 0, h), (cx + half_width, 0, h), up)
    half = math.radians(alpha_deg) * 0.5
    n_left = (math.cos(half), math.sin(half), 0.0)    # face A (x < cx), normal into the groove
    n_right = (-math.cos(half), math.sin(half), 0.0)  # face B (x > cx)
    crease_y = -depth
    mesh.quad((cx, crease_y, -h), (cx - half_width, 0, -h), (cx - half_width, 0, h), (cx, crease_y, h), n_left)
    mesh.quad((cx, crease_y, -h), (cx + half_width, 0, -h), (cx + half_width, 0, h), (cx, crease_y, h), n_right)


def write_gltf(out_dir, name, meshes):
    """meshes: list of (mesh name, Mesh, material index)."""
    blob = bytearray()
    buffer_views, accessors, gltf_meshes, nodes = [], [], [], []

    def add_view(data, target):
        while len(blob) % 4:
            blob.append(0)
        buffer_views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), "target": target})
        blob.extend(data)
        return len(buffer_views) - 1

    for mesh_name, mesh, material in meshes:
        pos = b"".join(struct.pack("<3f", *p) for p in mesh.positions)
        nrm = b"".join(struct.pack("<3f", *n) for n in mesh.normals)
        idx = b"".join(struct.pack("<I", i) for i in mesh.indices)
        pmin = [min(p[i] for p in mesh.positions) for i in range(3)]
        pmax = [max(p[i] for p in mesh.positions) for i in range(3)]
        base = len(accessors)
        accessors.append({"bufferView": add_view(pos, 34962), "componentType": 5126, "count": len(mesh.positions),
                          "type": "VEC3", "min": pmin, "max": pmax})
        accessors.append({"bufferView": add_view(nrm, 34962), "componentType": 5126, "count": len(mesh.normals),
                          "type": "VEC3"})
        accessors.append({"bufferView": add_view(idx, 34963), "componentType": 5125, "count": len(mesh.indices),
                          "type": "SCALAR"})
        gltf_meshes.append({"name": mesh_name, "primitives": [
            {"attributes": {"POSITION": base, "NORMAL": base + 1}, "indices": base + 2, "material": material}]})
        nodes.append({"name": mesh_name, "mesh": len(gltf_meshes) - 1})

    gltf = {
        "asset": {"version": "2.0", "generator": "GLab make_ao_analytic_scene.py"},
        "scene": 0,
        "scenes": [{"name": "AoTestAnalytic", "nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "materials": [
            {"name": "MatteGray", "pbrMetallicRoughness": {
                "baseColorFactor": [0.72, 0.72, 0.72, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.9}},
            {"name": "MatteGrayDoubleSided", "doubleSided": True, "pbrMetallicRoughness": {
                "baseColorFactor": [0.72, 0.72, 0.72, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.9}},
        ],
        "meshes": gltf_meshes,
        "buffers": [{"uri": name + ".bin", "byteLength": len(blob)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    (out_dir / (name + ".bin")).write_bytes(bytes(blob))
    path = out_dir / (name + ".gltf")
    path.write_text(json.dumps(gltf, indent=1) + "\n", encoding="utf-8")
    return path


def main():
    out_dir = Path(__file__).resolve().parent.parent / "media" / "ao_test_analytic"
    out_dir.mkdir(parents=True, exist_ok=True)

    meshes = []
    for i, t in enumerate(A.TESTS):
        cx = A.tile_center_x(i)
        mesh = Mesh()
        material = 0
        if t["kind"] == "bowl":
            add_bowl(mesh, cx, t["theta_deg"])
        elif t["kind"] == "sphere":
            add_sphere(mesh, cx)
        elif t["kind"] == "disk":
            add_floor(mesh, cx)
            meshes.append((t["name"] + "_floor", mesh, 0))
            mesh = Mesh()
            add_disk(mesh, cx)
            material = 1  # zero thickness, visible and occluding from both sides
        else:
            add_groove(mesh, cx, t["alpha_deg"])
        meshes.append((t["name"], mesh, material))

    path = write_gltf(out_dir, "ao_test_analytic", meshes)
    tris = sum(len(m.indices) // 3 for _, m, _ in meshes)
    print(f"Wrote {path} ({len(meshes)} meshes, {tris} tris)")
    for i, t in enumerate(A.TESTS):
        pos, target = A.camera_preset(i)
        print(f"  preset {i + 2}: {t['name']:<10} -camera {' '.join(f'{v:g}' for v in pos + target)}")


if __name__ == "__main__":
    main()

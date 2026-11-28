#!/usr/bin/env python3
"""Generate a clean opaque plane + vertical baffle glTF test scene for AO Lab stage 5 verification.

Geometry (Y-up, meters):
  - Floor plane: x in [-10, 10], z in [-10, 10], y = 0, normal = (0, 1, 0)
  - Opaque baffle box: x in [-0.2, 0.0], y in [0.0, 2.0], z in [-3.0, 3.0]
    Its +X face sits on x = 0:
      - Floor points with x > 1.5 (beyond AO radius) are unobstructed: V = 1, B = (0, 1, 0).
      - Floor points with 0 < x < radius are partially occluded on -X: V drops toward 0.5 at x = 0+,
        and bent normal B tilts toward +X (the open side).
"""

import json
import os
import struct
from pathlib import Path


def add_quad(positions, normals, uvs, indices, v0, v1, v2, v3, n):
    base = len(positions)
    for v, uv in zip((v0, v1, v2, v3), ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
        positions.append(v)
        normals.append(n)
        uvs.append(uv)
    indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])


def add_box(positions, normals, uvs, indices, x0, y0, z0, x1, y1, z1):
    # +X face
    add_quad(positions, normals, uvs, indices,
             (x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (1.0, 0.0, 0.0))
    # -X face
    add_quad(positions, normals, uvs, indices,
             (x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0), (-1.0, 0.0, 0.0))
    # +Y face
    add_quad(positions, normals, uvs, indices,
             (x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0), (0.0, 1.0, 0.0))
    # -Y face
    add_quad(positions, normals, uvs, indices,
             (x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), (0.0, -1.0, 0.0))
    # +Z face
    add_quad(positions, normals, uvs, indices,
             (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), (0.0, 0.0, 1.0))
    # -Z face
    add_quad(positions, normals, uvs, indices,
             (x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (0.0, 0.0, -1.0))


def main():
    out_dir = Path(__file__).resolve().parent.parent / "media" / "ao_test_baffle"
    out_dir.mkdir(parents=True, exist_ok=True)

    positions = []
    normals = []
    uvs = []
    indices = []

    # Large flat floor at y = 0 (CCW looking from +Y -> normal +Y)
    add_quad(positions, normals, uvs, indices,
             (-10.0, 0.0, 10.0), (10.0, 0.0, 10.0), (10.0, 0.0, -10.0), (-10.0, 0.0, -10.0),
             (0.0, 1.0, 0.0))

    # Opaque vertical baffle box on x in [-0.2, 0.0], y in [0.0, 2.0], z in [-3.0, 3.0]
    add_box(positions, normals, uvs, indices, -0.2, 0.0, -3.0, 0.0, 2.0, 3.0)

    pos_bytes = b"".join(struct.pack("<3f", *p) for p in positions)
    nrm_bytes = b"".join(struct.pack("<3f", *n) for n in normals)
    uv_bytes = b"".join(struct.pack("<2f", *t) for t in uvs)
    idx_bytes = b"".join(struct.pack("<I", i) for i in indices)

    pos_off = 0
    nrm_off = pos_off + len(pos_bytes)
    uv_off = nrm_off + len(nrm_bytes)
    idx_off = uv_off + len(uv_bytes)
    blob = pos_bytes + nrm_bytes + uv_bytes + idx_bytes

    bin_path = out_dir / "ao_test_baffle.bin"
    bin_path.write_bytes(blob)

    pmin = [min(p[i] for p in positions) for i in range(3)]
    pmax = [max(p[i] for p in positions) for i in range(3)]

    gltf = {
        "asset": {"version": "2.0", "generator": "GLab make_ao_test_scene.py"},
        "scene": 0,
        "scenes": [{"name": "AoTestBaffle", "nodes": [0]}],
        "nodes": [{"name": "FloorAndBaffle", "mesh": 0}],
        "materials": [
            {
                "name": "MatteGray",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.72, 0.72, 0.72, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.9,
                },
            }
        ],
        "meshes": [
            {
                "name": "FloorAndBaffleMesh",
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                        "indices": 3,
                        "material": 0,
                    }
                ],
            }
        ],
        "buffers": [{"uri": "ao_test_baffle.bin", "byteLength": len(blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": pos_off, "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": nrm_off, "byteLength": len(nrm_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": uv_off, "byteLength": len(uv_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": idx_off, "byteLength": len(idx_bytes), "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(positions),
                "type": "VEC3",
                "min": pmin,
                "max": pmax,
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": len(normals),
                "type": "VEC3",
            },
            {
                "bufferView": 2,
                "componentType": 5126,
                "count": len(uvs),
                "type": "VEC2",
            },
            {
                "bufferView": 3,
                "componentType": 5125,
                "count": len(indices),
                "type": "SCALAR",
            },
        ],
    }

    gltf_path = out_dir / "ao_test_baffle.gltf"
    gltf_path.write_text(json.dumps(gltf, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {gltf_path} ({len(positions)} verts, {len(indices) // 3} tris)")


if __name__ == "__main__":
    main()

"""Convert an OBJ/MTL scene to glTF (.gltf + .bin + textures) for AO Lab test scenes (plan §9.1).

Two steps, because the second one needs PIL, which Blender's Python does not have:

    blender -b --factory-startup --python tools/convert_obj_to_gltf.py -- <in.obj> <out.gltf>
    python tools/convert_obj_to_gltf.py --fix-alpha <out.gltf> [--cutoff 0.5]

1. Blender imports the OBJ and exports glTF. Its importer maps OBJ +Y up to Blender +Z up and the exporter maps it back,
   so coordinates are unchanged.
2. Alpha modes. Cutout foliage often keeps its mask only in the alpha channel of map_Kd (San Miguel has no map_d at
   all), which the OBJ importer ignores, so those materials come out opaque: the leaves render as solid quads. Every
   material whose base color texture has real transparency in its alpha channel becomes alphaMode MASK (alphaCutoff
   0.5), which is what the rasterizer's alpha test and the RTAO reference's alpha test both expect. Materials with a
   constant alpha < 1 stay BLEND. Nothing else in the file is changed.
"""

import json
import sys
from pathlib import Path


def blender_convert(obj_path: Path, gltf_path: Path) -> None:
    import bpy  # only available inside Blender

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.obj_import(filepath=str(obj_path))
    # The importer stores the OBJ -> Blender axis change as an object rotation; bake it into the vertices so the exported
    # nodes have identity transforms (the exporter's own Z-up -> Y-up conversion then restores the OBJ coordinates).
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

    gltf_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(gltf_path),
        export_format="GLTF_SEPARATE",
        export_texture_dir="textures",
        export_image_format="AUTO",
        export_materials="EXPORT",
        export_normals=True,
        export_texcoords=True,
        export_tangents=False,
        export_cameras=False,
        export_lights=False,
        export_apply=False,
        export_yup=True,
    )


def image_has_cutout(path: Path, cache: dict) -> bool:
    if path in cache:
        return cache[path]
    from PIL import Image

    result = False
    try:
        with Image.open(path) as im:
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                alpha = im.convert("RGBA").getchannel("A")
                lo, _ = alpha.getextrema()
                if lo < 128:
                    hist = alpha.histogram()
                    result = sum(hist[:128]) > 0.01 * sum(hist)  # at least 1% of the texels are cut out
    except OSError as e:
        print(f"[fix-alpha] cannot read {path}: {e}")
    cache[path] = result
    return result


def fix_alpha_modes(gltf_path: Path, cutoff: float) -> None:
    doc = json.loads(gltf_path.read_text(encoding="utf-8"))
    textures = doc.get("textures", [])
    images = doc.get("images", [])
    cache = {}
    counts = {"MASK": 0, "BLEND": 0, "OPAQUE": 0}
    for material in doc.get("materials", []):
        pbr = material.get("pbrMetallicRoughness", {})
        constant_alpha = pbr.get("baseColorFactor", [1, 1, 1, 1])[3]
        tex = pbr.get("baseColorTexture")
        cutout = False
        if tex is not None:
            source = textures[tex["index"]].get("source")
            uri = images[source].get("uri") if source is not None else None
            if uri:
                cutout = image_has_cutout(gltf_path.parent / uri, cache)
        if cutout:
            material["alphaMode"] = "MASK"
            material["alphaCutoff"] = cutoff
        elif constant_alpha < 1.0:
            material["alphaMode"] = "BLEND"
            material.pop("alphaCutoff", None)
        else:
            material.pop("alphaMode", None)  # OPAQUE
            material.pop("alphaCutoff", None)
        counts[material.get("alphaMode", "OPAQUE")] += 1
    gltf_path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"[fix-alpha] {gltf_path.name}: {len(doc.get('materials', []))} materials -> {counts} (cutoff {cutoff})")


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    cutoff = 0.5
    if "--cutoff" in argv:
        i = argv.index("--cutoff")
        cutoff = float(argv[i + 1])
        del argv[i:i + 2]
    if len(argv) == 2 and argv[0] == "--fix-alpha":
        fix_alpha_modes(Path(argv[1]).resolve(), cutoff)
        return 0
    if len(argv) == 2:
        blender_convert(Path(argv[0]).resolve(), Path(argv[1]).resolve())
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())

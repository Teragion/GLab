"""Fetch and prepare the third-party AO test scenes (plan §9.1) into git-ignored folders under media/.

    python tools/fetch_test_scenes.py [bistro] [san_miguel] [--blender <path to blender.exe>]

Every step is skipped when its output already exists, so the script can be re-run after an interruption.

Amazon Lumberyard Bistro -> media/bistro/
    Source: https://github.com/NVIDIA-RTX/RTXDI-Assets (MIT for the repository; the Bistro scene itself is
    Amazon Lumberyard's, CC BY 4.0, https://developer.nvidia.com/orca/amazon-lumberyard-bistro). glTF with DDS textures,
    exterior plus the cafe interior, about 2.3 GB through Git LFS. Needs git and git-lfs.
    A sparse checkout takes only bistro/ and environment/. bistro/bistro_aolab.gltf is a copy of bistro.gltf without
    KHR_materials_transmission: Donut's forward transmissive path produced NaN on the glass, which the exposure histogram
    (and bloom) then spread over the whole frame. The glass becomes opaque, for the rasterizer and RTAO alike.

San Miguel 2.1 -> media/san_miguel/
    Source: https://casual-effects.com/data (McGuire Computer Graphics Archive), modelled by Guillermo M. Leal Llaguno;
    free for research and educational use with attribution (license.txt in the archive). OBJ/MTL, 535 MB zip, about
    10 M triangles. Converted to san_miguel.gltf by tools/convert_obj_to_gltf.py (Blender, then alpha / material fixes).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MEDIA = ROOT / "media"
CONVERTER = ROOT / "tools" / "convert_obj_to_gltf.py"

BISTRO_REPO = "https://github.com/NVIDIA-RTX/RTXDI-Assets"
SAN_MIGUEL_URL = "https://casual-effects.com/g3d/data10/research/model/San_Miguel/San_Miguel.zip"
SAN_MIGUEL_SIZE = 535519642


def run(cmd, **kwargs):
    print("[fetch] $", " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True, **kwargs)


def strip_transmission(src: Path, dst: Path) -> None:
    doc = json.loads(src.read_text(encoding="utf-8"))
    removed = 0
    for material in doc.get("materials", []):
        extensions = material.get("extensions", {})
        if extensions.pop("KHR_materials_transmission", None) is not None:
            removed += 1
        extensions.pop("KHR_materials_ior", None)
    for key in ("extensionsUsed", "extensionsRequired"):
        if key in doc:
            doc[key] = [e for e in doc[key] if e not in ("KHR_materials_transmission", "KHR_materials_ior")]
    dst.write_text(json.dumps(doc), encoding="utf-8")
    print(f"[fetch] {dst.relative_to(ROOT)}: transmission removed from {removed} materials")


def fetch_bistro() -> None:
    target = MEDIA / "bistro"
    gltf = target / "bistro" / "bistro.gltf"
    if not (target / ".git").exists():
        env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}
        run(["git", "clone", "--depth", "1", "--no-checkout", BISTRO_REPO, target], env=env)
        run(["git", "-C", target, "sparse-checkout", "set", "bistro", "environment"], env=env)
        run(["git", "-C", target, "checkout"], env=env)
    if not gltf.exists() or gltf.stat().st_size < 1024:   # still an LFS pointer
        run(["git", "-C", target, "lfs", "pull", "--include=bistro/**,*.json,environment/**,LICENSE"])
    derived = target / "bistro" / "bistro_aolab.gltf"
    if not derived.exists() or derived.stat().st_mtime < gltf.stat().st_mtime:
        strip_transmission(gltf, derived)
    print(f"[fetch] Bistro ready: {derived.relative_to(ROOT)}")


def find_blender(explicit: str) -> Path:
    if explicit:
        return Path(explicit)
    found = shutil.which("blender")
    if found:
        return Path(found)
    candidates = sorted(Path("C:/Program Files/Blender Foundation").glob("Blender */blender.exe"), reverse=True)
    if candidates:
        return candidates[0]
    sys.exit("[fetch] Blender not found: pass --blender <path to blender.exe>")


def download(url: str, dst: Path, expected_size: int) -> None:
    if dst.exists() and dst.stat().st_size == expected_size:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"[fetch] downloading {url} ({expected_size / 1e6:.0f} MB)")
    with urllib.request.urlopen(url) as response, open(tmp, "wb") as out:
        shutil.copyfileobj(response, out, length=1 << 20)
    if tmp.stat().st_size != expected_size:
        sys.exit(f"[fetch] {tmp.name}: got {tmp.stat().st_size} bytes, expected {expected_size}")
    tmp.replace(dst)


def fetch_san_miguel(blender: str) -> None:
    target = MEDIA / "san_miguel"
    archive = target / "download" / "San_Miguel.zip"
    source = target / "src"
    obj = source / "san-miguel.obj"
    gltf = target / "san_miguel.gltf"

    download(SAN_MIGUEL_URL, archive, SAN_MIGUEL_SIZE)
    if not obj.exists():
        print(f"[fetch] extracting {archive.name}")
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():   # stay inside src/
                if name.startswith(("/", "\\")) or ".." in Path(name).parts:
                    sys.exit(f"[fetch] unexpected path in archive: {name}")
            z.extractall(source)
    if not gltf.exists():
        run([find_blender(blender), "-b", "--factory-startup", "--python", CONVERTER, "--", obj, gltf])
        run([sys.executable, CONVERTER, "--fix-alpha", gltf])
    print(f"[fetch] San Miguel ready: {gltf.relative_to(ROOT)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", nargs="*", help="bistro and/or san_miguel (default: both)")
    parser.add_argument("--blender", default="", help="path to blender.exe (default: PATH, then Program Files)")
    args = parser.parse_args()
    scenes = args.scenes or ["bistro", "san_miguel"]
    unknown = set(scenes) - {"bistro", "san_miguel"}
    if unknown:
        parser.error(f"unknown scene(s): {', '.join(sorted(unknown))}")
    if "bistro" in scenes:
        fetch_bistro()
    if "san_miguel" in scenes:
        fetch_san_miguel(args.blender)
    return 0


if __name__ == "__main__":
    sys.exit(main())

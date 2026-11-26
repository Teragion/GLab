"""Downloads the Poly Haven HDRIs listed in media/env/README.md (CC0) into media/env/.

Usage: python tools/fetch_env_maps.py [resolution]   (default 2k; Poly Haven offers 1k, 2k, 4k, 8k, ...)
Files that already exist are skipped. Download URLs come from the Poly Haven API (https://api.polyhaven.com/files/<id>).
"""
import json
import sys
import urllib.request
from pathlib import Path

ASSETS = [
    "kloofendal_48d_partly_cloudy_puresky",   # outdoor, partly cloudy sky, strong sun direction
    "studio_small_09",                        # indoor studio, distinct area lights
]
USER_AGENT = "ao-lab-asset-fetch"


def fetch_json(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request) as response:
        return json.load(response)


def main():
    resolution = sys.argv[1] if len(sys.argv) > 1 else "2k"
    out_dir = Path(__file__).resolve().parent.parent / "media" / "env"
    out_dir.mkdir(parents=True, exist_ok=True)

    for asset in ASSETS:
        info = fetch_json(f"https://api.polyhaven.com/files/{asset}")["hdri"][resolution]["hdr"]
        target = out_dir / Path(info["url"]).name
        if target.exists() and target.stat().st_size == info["size"]:
            print(f"{target.name}: already present")
            continue

        print(f"{target.name}: downloading {info['size'] / 1e6:.1f} MB")
        request = urllib.request.Request(info["url"], headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request) as response:
            data = response.read()
        if len(data) != info["size"]:
            raise SystemExit(f"{target.name}: size mismatch ({len(data)} != {info['size']})")
        target.write_bytes(data)


if __name__ == "__main__":
    main()

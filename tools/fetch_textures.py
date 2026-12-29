#!/usr/bin/env python3
"""
Download the CC0 PBR textures used by the stadium scene.

Both sources are CC0 (public domain), so no attribution is required.

  ambientCG  -> https://ambientcg.com   (zip per material, 4 maps inside)
  Poly Haven -> https://polyhaven.com   (individual jpg via JSON API)

Usage:
    python tools/fetch_textures.py                 # everything, 1k
    python tools/fetch_textures.py --only grass    # one material
    python tools/fetch_textures.py --res 2k        # bigger (more disk)
    python tools/fetch_textures.py --out /tmp/x    # somewhere else

Only Color / NormalGL / Roughness / AO are kept and renamed to
assets/textures/<name>_<map>.jpg. Zips and unused maps are deleted, since
NormalDX / Displacement / .blend / .usdc are useless for our renderer.
"""

import argparse
import io
import os
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(ROOT, "assets", "textures")

# local name -> ambientCG asset id.  Change these if you prefer another look;
# browse https://ambientcg.com/list and drop in any id you like.
AMBIENTCG = {
    "grass":    "Grass004",           # pitch turf (stripes added in shader)
    "snow":     "Snow015",            # pitch when the snow preset is active
    "concrete": "Concrete034",         # stands, walls, stairs
    "steel":    "CorrugatedSteel009",  # roof panels
    "metal":    "Metal064",            # trusses, railings, floodlight towers
    "seat":     "Plastic013A",         # seat plastic (colour via vertex data)
    "asphalt":  "Asphalt033",          # avenue, car park, tunnel floor
    "paving":   "PavingStones138",     # stadium plaza
    "sand":     "Ground054",           # shoreline / beach strip
    "fabric":   "Fabric087",           # banners / ad boards
}

# Poly Haven assets: local name -> (asset id, map key in their JSON API)
POLYHAVEN = {
    "grass_patch": ("grass_medium_01", "Diffuse"),
}

KEEP = ("Color", "NormalGL", "Roughness", "AmbientOcclusion")
SUFFIX = {
    "Color": "color",
    "NormalGL": "normal",
    "Roughness": "rough",
    "AmbientOcclusion": "ao",
}

UA = {"User-Agent": "stadium-football-3d-coursework/1.0"}


def fetch(url, timeout=120):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def human(n):
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n / 1e3:.0f} kB"


def get_ambientcg(name, asset, res, out):
    url = f"https://ambientcg.com/get?file={asset}_{res}-JPG.zip"
    print(f"  {name:<11} {asset:<20} {res}", end="  ", flush=True)
    try:
        blob = fetch(url)
    except Exception as e:
        print(f"FAILED ({e})")
        return 0
    print(f"zip {human(len(blob))} ->", end="  ", flush=True)

    written = 0
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for member in z.namelist():
            base = os.path.basename(member)
            for key in KEEP:
                # Concrete034_1K-JPG_Color.jpg
                if base.endswith(f"_{key}.jpg"):
                    dest = os.path.join(out, f"{name}_{SUFFIX[key]}.jpg")
                    with z.open(member) as src, open(dest, "wb") as dst:
                        data = src.read()
                        dst.write(data)
                    written += 1
                    print(f"{SUFFIX[key]} {human(len(data))}", end=" ")
    if not written:
        print("FAILED (no maps matched)")
    print()
    return written


def get_polyhaven(name, asset, key, out):
    url = f"https://api.polyhaven.com/files/{asset}"
    print(f"  {name:<11} {asset:<20} api", end="  ", flush=True)
    try:
        import json

        files = json.loads(fetch(url))
        url = files[key]["1k"]["jpg"]["url"]
        blob = fetch(url)
    except Exception as e:
        print(f"FAILED ({e})")
        return 0
    dest = os.path.join(out, f"{name}_{SUFFIX.get(key, key.lower())}.jpg")
    with open(dest, "wb") as f:
        f.write(blob)
    print(f"jpg {human(len(blob))}")
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="1k", choices=["1k", "2k", "4k"])
    ap.add_argument("--only", nargs="*", help="only these local names")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    only = set(args.only) if args.only else None

    print(f"destination: {args.out}\n")
    total = 0
    for name, asset in AMBIENTCG.items():
        if only and name not in only:
            continue
        total += get_ambientcg(name, asset, args.res, args.out)
    for name, (asset, key) in POLYHAVEN.items():
        if only and name not in only:
            continue
        total += get_polyhaven(name, asset, key, args.out)

    print(f"\n{total} image(s) written")
    if not total:
        sys.exit(1)


if __name__ == "__main__":
    main()

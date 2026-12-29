#!/usr/bin/env python3
"""Convert Mixamo FBX downloads into the stadium's character assets.

    python tools/prepare_mixamo.py [--source ~/Downloads] [--only maria]

For each character this writes one skinned base mesh and one small JSON file
per animation clip:

    assets/models/players/<name>/base.gltf + base.bin + textures/*.png
    assets/models/players/<name>/clips/<clip>.json

assimp does the FBX -> glTF2 conversion (no Blender needed). The clip JSONs
keep only animation channels, keyed by node name, so every clip can share the
one base skeleton.
"""

import argparse
import base64
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "assets" / "models" / "players"
MAX_TEXTURE = 1024

CHARACTERS = {
    "maria": {
        "base": "Soccer Pass.fbx",
        "clips": {
            "pass": "Soccer Pass.fbx",
            "clap": "Clapping.fbx",
            "disappointed": "Disappointed.fbx",
            "head_shake": "Annoyed Head Shake.fbx",
            "lay_a": "Female Laying Pose.fbx",
            "lay_b": "Female Laying Pose(1).fbx",
            "lay_c": "Female Laying Pose(2).fbx",
        },
    },
    "player": {
        "base": "Idle(1).fbx",
        "clips": {
            "idle": "Idle(1).fbx",
            "scissor_kick": "Scissor Kick.fbx",
            "header": "Soccer Header.fbx",
            "jog": "Strike Foward Jog(1).fbx",
            "penalty_kick": "Soccer Penalty Kick.fbx",
            "chip": "Chip.fbx",
            "defeat": "Defeat.fbx",
            "stand_up": "Standing Up.fbx",
            "dance_gangnam": "Gangnam Style.fbx",
            "dance_macarena": "Macarena Dance.fbx",
            "dance_1990": "Breakdance 1990.fbx",
            "dance_freezes": "Breakdance Freezes.fbx",
            "dance_footwork": "Breakdance Footwork To Idle.fbx",
        },
    },
}

COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16,
             5123: np.uint16, 5125: np.uint32, 5126: np.float32}


def convert(source, destination):
    """Run assimp on one FBX; returns the parsed glTF and its binary blob."""
    result = subprocess.run(
        ["assimp", "export", str(source), str(destination), "-f", "gltf2"],
        capture_output=True, text=True)
    if result.returncode != 0 or not destination.exists():
        raise RuntimeError(f"assimp failed on {source.name}:\n{result.stderr}")

    with open(destination, "r", encoding="utf-8") as handle:
        gltf = json.load(handle)
    buffer_path = destination.with_name(gltf["buffers"][0]["uri"])
    blob = buffer_path.read_bytes()
    return gltf, blob


def accessor(gltf, blob, index, dtype):
    """Read one accessor as an (count, components) numpy array."""
    accessor_data = gltf["accessors"][index]
    view = gltf["bufferViews"][accessor_data["bufferView"]]
    offset = view.get("byteOffset", 0) + accessor_data.get("byteOffset", 0)
    components = COMPONENTS[accessor_data["type"]]
    count = accessor_data["count"]
    array = np.frombuffer(blob, dtype=np.dtype(dtype).newbyteorder("<"),
                          count=count * components, offset=offset)
    array = array.reshape(count, components).astype(np.float64)
    if accessor_data.get("normalized"):
        array /= np.iinfo(dtype).max
    return array


def write_textures(gltf, destination):
    """Decode the base64 PNGs assimp embeds, and point the glTF at the files.

    Mixamo textures can be 4k square; downscaling keeps the repository and
    the iGPU's texture memory sane, and the characters are small on screen.
    """
    texture_dir = destination / "textures"
    texture_dir.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(gltf.get("images", [])):
        uri = image.get("uri", "")
        if not uri.startswith("data:"):
            continue
        header, payload = uri.split(",", 1)
        extension = ".png" if "png" in header else ".jpg"
        name = f"texture_{index}{extension}"
        picture = Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")
        picture.thumbnail((MAX_TEXTURE, MAX_TEXTURE))
        picture.save(texture_dir / name, optimize=True)
        image["uri"] = f"textures/{name}"


def write_base(gltf, blob, destination, base_name):
    """Save the skinned mesh/skeleton; clips live in their own files."""
    gltf = {**gltf}
    gltf.pop("animations", None)
    write_textures(gltf, destination)
    gltf["buffers"][0]["uri"] = "base.bin"
    (destination / "base.bin").write_bytes(blob)
    with open(destination / "base.gltf", "w", encoding="utf-8") as handle:
        json.dump(gltf, handle, separators=(",", ":"))
    print(f"  base: {len(gltf['nodes'])} nodes, "
          f"{len(gltf['meshes'])} meshes, "
          f"{len(gltf['skins'][0]['joints'])} joints")


def write_clip(gltf, blob, destination, clip_name, source_name):
    """Keep animation channels only, keyed by node name."""
    if not gltf.get("animations"):
        print(f"  ! {clip_name}: no animation in {source_name}")
        return

    animation = gltf["animations"][0]
    channels = []
    duration = 0.0
    for channel in animation["channels"]:
        path = channel["target"]["path"]
        if path not in ("translation", "rotation", "scale"):
            continue
        node = gltf["nodes"][channel["target"]["node"]].get("name")
        sampler = animation["samplers"][channel["sampler"]]
        times = accessor(gltf, blob, sampler["input"], np.float32)[:, 0]
        components = {"translation": 3, "rotation": 4, "scale": 3}[path]
        values = accessor(gltf, blob, sampler["output"], np.float32)
        values = values.reshape(-1, components)
        duration = max(duration, float(times[-1]))
        channels.append({
            "node": node,
            "path": path,
            "interpolation": sampler.get("interpolation", "LINEAR"),
            "times": np.round(times, 6).tolist(),
            "values": np.round(values, 6).tolist(),
        })

    clip = {
        "name": clip_name,
        "source": source_name,
        "duration": round(duration, 4),
        "channels": channels,
    }
    clip_dir = destination / "clips"
    clip_dir.mkdir(exist_ok=True)
    path = clip_dir / f"{clip_name}.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(clip, handle, separators=(",", ":"))
    print(f"  clip {clip_name:18s} {duration:5.2f}s  "
          f"{len(channels):3d} channels  {path.stat().st_size // 1024} KB")


def prepare(name, spec, source_dir, only):
    if only and name not in only:
        return
    destination = DEST / name
    destination.mkdir(parents=True, exist_ok=True)
    print(f"{name}: {spec['base']}")

    with tempfile.TemporaryDirectory(prefix="mixamo-") as temporary:
        temporary = Path(temporary)
        cache = {}

        def converted(filename):
            if filename not in cache:
                gltf_path = temporary / f"clip_{len(cache)}.gltf"
                cache[filename] = convert(source_dir / filename, gltf_path)
            return cache[filename]

        base_gltf, base_blob = converted(spec["base"])
        write_base(base_gltf, base_blob, destination, spec["base"])

        for clip_name, filename in spec["clips"].items():
            gltf, blob = converted(filename)
            write_clip(gltf, blob, destination, clip_name, filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--only", action="append", choices=sorted(CHARACTERS),
                        help="convert just this character (repeatable)")
    arguments = parser.parse_args()

    if not arguments.source.is_dir():
        parser.error(f"source directory not found: {arguments.source}")

    for name, spec in CHARACTERS.items():
        prepare(name, spec, arguments.source, arguments.only)
    print("done")


if __name__ == "__main__":
    sys.exit(main())

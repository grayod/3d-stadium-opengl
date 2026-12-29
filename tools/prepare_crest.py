#!/usr/bin/env python3
"""Bake the downloaded Manchester United crest model into a flat texture.

Model: "Manchester United" by Suraj-456tyu (Sketchfab), CC-BY-4.0 -
see assets/models/manchester_united/license.txt.

The Sketchfab glTF is an extruded 3D crest with ~137,000 triangles and flat
material colours. Drawing it as a texture keeps the stadium light: one
transparent PNG on a few quads instead of a heavy mesh.

Usage:
    python tools/prepare_crest.py
    python tools/prepare_crest.py --input path/to/scene.gltf --output out.png
"""

import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_INPUT = os.path.join(ROOT, "assets", "models", "manchester_united",
                             "scene.gltf")
DEFAULT_OUTPUT = os.path.join(ROOT, "assets", "textures",
                              "manchester_united.png")

COMPONENT = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}


def read_accessor(gltf, blob, index):
    accessor = gltf["accessors"][index]
    view = gltf["bufferViews"][accessor["bufferView"]]
    dtype = COMPONENT[accessor["componentType"]]
    components = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[accessor["type"]]
    offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    data = np.frombuffer(blob, dtype=np.dtype(dtype).newbyteorder("<"),
                         count=accessor["count"] * components, offset=offset)
    return data.reshape(accessor["count"], components).copy()


def node_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    matrix = np.eye(4)
    if "scale" in node:
        matrix = np.diag(list(node["scale"]) + [1.0]) @ matrix
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        rotation = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0],
            [0, 0, 0, 1],
        ])
        matrix = rotation @ matrix
    if "translation" in node:
        translation = np.eye(4)
        translation[:3, 3] = node["translation"]
        matrix = translation @ matrix
    return matrix


def linear_to_srgb(colour):
    colour = np.clip(colour, 0.0, 1.0)
    return np.where(colour <= 0.0031308, colour * 12.92,
                    1.055 * np.power(colour, 1.0 / 2.4) - 0.055)


def collect_triangles(gltf, blob):
    """Every triangle in world space with its material's flat colour."""
    triangles = []

    def visit(index, parent):
        node = gltf["nodes"][index]
        matrix = parent @ node_matrix(node)
        if "mesh" in node:
            for primitive in gltf["meshes"][node["mesh"]]["primitives"]:
                positions = read_accessor(
                    gltf, blob, primitive["attributes"]["POSITION"]).astype(np.float64)
                world = (matrix @ np.c_[positions, np.ones(len(positions))].T).T[:, :3]
                indices = read_accessor(gltf, blob, primitive["indices"]).reshape(-1, 3)
                material = gltf["materials"][primitive["material"]]
                colour = material["pbrMetallicRoughness"]["baseColorFactor"][:3]
                rgb = tuple(int(round(value * 255))
                            for value in linear_to_srgb(colour))
                triangles.append((world, indices, rgb))
        for child in node.get("children", []):
            visit(child, matrix)

    for root in gltf["scenes"][gltf.get("scene", 0)]["nodes"]:
        visit(root, np.eye(4))
    return triangles


def render_crest(gltf_path, output_path, size=1024, supersample=2):
    with open(gltf_path, "r", encoding="utf-8") as handle:
        gltf = json.load(handle)
    base = os.path.dirname(gltf_path)
    with open(os.path.join(base, gltf["buffers"][0]["uri"]), "rb") as handle:
        blob = handle.read()

    triangles = collect_triangles(gltf, blob)
    all_points = np.concatenate([world for world, _, _ in triangles])
    low, high = all_points.min(axis=0), all_points.max(axis=0)

    # Front view from +Z: x right, y up. Square canvas with a small margin.
    pad = 0.03
    width, height = high[0] - low[0], high[1] - low[1]
    span = max(width, height) * (1.0 + 2.0 * pad)
    centre_x, centre_y = (low[0] + high[0]) * 0.5, (low[1] + high[1]) * 0.5

    canvas = size * supersample
    scale = (canvas - 1) / span

    def project(points):
        return np.stack([
            (points[:, 0] - centre_x) * scale + canvas * 0.5,
            canvas * 0.5 - (points[:, 1] - centre_y) * scale,
        ], axis=1)

    polygons = []
    for world, indices, rgb in triangles:
        screen = project(world)
        depth = world[:, 2]
        for triangle in indices:
            polygons.append((float(depth[triangle].mean()),
                             [tuple(screen[i]) for i in triangle], rgb))
    polygons.sort(key=lambda item: item[0])

    # Transparent background with the crest red in its RGB, so mipmaps and
    # resizing do not bleed a dark halo around the edges.
    image = Image.new("RGBA", (canvas, canvas), (170, 0, 10, 0))
    draw = ImageDraw.Draw(image)
    for _, points, rgb in polygons:
        draw.polygon(points, fill=rgb + (255,))

    if supersample > 1:
        image = image.resize((size, size), Image.LANCZOS)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    image.save(output_path)
    print(f"wrote {output_path} ({size}x{size})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--size", type=int, default=1024)
    args = parser.parse_args()
    render_crest(args.input, args.output, args.size)


if __name__ == "__main__":
    main()

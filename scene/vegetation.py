"""Sakura trees loaded from the downloaded low-poly glTF model.

Model: "Sakura Tree 01 - Low Poly Model" by Jogoss (Sketchfab), CC-BY-4.0 -
see assets/models/sakura_tree/LICENSE.txt.

The glTF stores the tree Z-up with its own node transforms (a Sketchfab axis
fix and a 0.01 scale). The simple loader reads raw mesh data and ignores
nodes, so the mesh is rotated upright and scaled to metres here, once, and
the result is shared by every tree.
"""

import os

import numpy as np

from gfx import math3d
from gfx.mesh import Mesh
from gfx.model import load_gltf_meshes
from gfx.paths import asset_path
from scene import layout
from scene.objects import Obj

SAKURA_HEIGHT = 7.0            # metres, tallest blossom


def sakura_positions():
    """Where the trees stand: two by the bridge landing, two at the waterfront."""
    return [
        (layout.DECK_HALF_X - 9.0, 34.0),
        (layout.DECK_HALF_X - 9.0, -34.0),
        (layout.SHORE_X + 12.0, 41.0),
        (layout.SHORE_X + 12.0, -41.0),
    ]


def build_sakura_trees():
    """Every tree shares the same meshes; only the placement matrix differs."""
    parts = load_gltf_meshes(
        os.path.join(asset_path("models", "sakura_tree"), "scene.gltf"))

    # The model is centimetre-ish: scale it so the tallest point is
    # SAKURA_HEIGHT metres. Rotation maps z (up) to y, so raw z is the height.
    tallest = max(float(part.vertices[:, 2].max()) for part in parts)
    scale = SAKURA_HEIGHT / max(tallest, 1e-6)

    meshes = [(part.material, _upright_mesh(part, scale)) for part in parts]

    objects = []
    for index, (x, z) in enumerate(sakura_positions()):
        model = (math3d.translation(x, layout.Y_DECK, z)
                 @ math3d.rotation_y((index * 137.0) % 360.0))
        for material, mesh in meshes:
            key = ("sakura_bark" if "bark" in material.lower()
                   else "sakura_leaves")
            objects.append(Obj(f"sakura {key}", mesh, key, model=model))
    return objects


def _upright_mesh(part, scale):
    return Mesh(_upright_vertices(part.vertices, scale), part.indices)


def _upright_vertices(source, scale):
    """Z-up -> Y-up, scale to metres, renormalise normals, keep UVs."""
    positions, normals = source[:, 0:3], source[:, 3:6]

    vertices = np.empty_like(source)
    vertices[:, 0] = positions[:, 0] * scale
    vertices[:, 1] = positions[:, 2] * scale
    vertices[:, 2] = -positions[:, 1] * scale

    rotated = np.empty_like(normals)
    rotated[:, 0] = normals[:, 0]
    rotated[:, 1] = normals[:, 2]
    rotated[:, 2] = -normals[:, 1]
    lengths = np.linalg.norm(rotated, axis=1, keepdims=True)
    lengths[lengths < 1e-9] = 1.0
    vertices[:, 3:6] = rotated / lengths
    vertices[:, 6:8] = source[:, 6:8]
    return vertices

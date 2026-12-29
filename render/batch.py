"""Fold the many small static objects into a few big meshes.

The scene is built from ~120 objects and most of them are tiny — 80 of them are
fish. Every object costs a VAO bind and a dozen uniform calls per frame, which
on a weak CPU is far more expensive than the handful of triangles it draws.

Before the first frame, every static object is baked into world space and
merged with the others that use the same shader, surface and tint. Instanced
meshes stay as they are, and so do the few objects the shadow pass skips by
name. The result is the same picture with roughly a fifth of the draw calls.
"""

import numpy as np

from gfx import math3d
from gfx.mesh import InstancedMesh, Mesh
from scene.objects import Obj

# The shadow pass deliberately ignores these (they are huge and sit on the
# ground), so they must keep their names and stay out of the merge.
SHADOW_EXEMPT = ("sea floor", "world base", "land apron", "pitch")


def merge_static(objects):
    """Return the same scene with static meshes combined per material."""
    groups = {}
    for obj in objects:
        if (isinstance(obj.mesh, InstancedMesh)
                or obj.name in SHADOW_EXEMPT):
            groups[("alone", id(obj))] = [obj]
        else:
            groups.setdefault(_group_key(obj), []).append(obj)

    merged = []
    for group in groups.values():
        merged.append(group[0] if len(group) == 1 else _merge(group))
    return merged


def _group_key(obj):
    """Objects may merge when they draw with identical render state."""
    if isinstance(obj.surface, dict):
        surface = id(obj.surface)
    else:
        surface = obj.surface
    tint = None if obj.tint is None else tuple(
        float(value) for value in np.asarray(obj.tint, np.float32).ravel())
    return obj.kind, surface, tint


def _merge(objects):
    """Bake every member into one mesh and one identity-model object."""
    first = objects[0]
    vertices = []
    indices = []
    base = 0

    for obj in objects:
        data = np.asarray(obj.mesh.vertices, np.float32).reshape(-1, 8)
        model = np.asarray(obj.model, np.float32)
        normal = math3d.normal_matrix(model)

        block = np.empty_like(data)
        block[:, :3] = data[:, :3] @ model[:3, :3].T + model[:3, 3]
        normals = data[:, 3:6] @ normal.T
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        lengths[lengths < 1e-9] = 1.0
        block[:, 3:6] = normals / lengths
        block[:, 6:8] = data[:, 6:8]

        vertices.append(block)
        indices.append(np.asarray(obj.mesh.indices, np.uint32) + base)
        base += len(block)

    mesh = Mesh(np.concatenate(vertices), np.concatenate(indices))
    merged = Obj(f"{first.name} +{len(objects) - 1}", mesh, first.surface,
                 kind=first.kind)
    merged.tint = first.tint
    return merged

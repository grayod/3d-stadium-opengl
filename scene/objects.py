"""A drawable: one mesh, one surface, and where it sits in the world."""

import numpy as np

from gfx import math3d


class Obj:
    def __init__(self, name, mesh, surface, kind="lit", model=None):
        self.name = name
        self.mesh = mesh
        self.surface = surface      # surface-table key, material dict, or None
        self.kind = kind            # "lit", "water", ...
        self.model = math3d.identity() if model is None else model
        self.tint = None

        # Uniforms want column-major bytes and these matrices never change, so
        # transpose them once instead of once per frame per object.
        self.model_data = _column_major(self.model)
        self.normal_data = _column_major(math3d.normal_matrix(self.model))
        self._bounds = None

    def bounds(self):
        """World-space bounding sphere (center, radius), computed once."""
        if self._bounds is None:
            matrix = np.asarray(self.model, np.float64)
            linear = matrix[:3, :3]
            center = linear @ np.asarray(self.mesh.center) + matrix[:3, 3]
            scale = max(float(np.linalg.norm(linear[:, axis]))
                        for axis in range(3))
            self._bounds = (tuple(float(value) for value in center),
                            float(self.mesh.radius * scale))
        return self._bounds


def _column_major(matrix):
    return np.ascontiguousarray(np.asarray(matrix, np.float32).T)

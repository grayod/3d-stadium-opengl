"""Small procedural fish on the shallow sea floor."""

from math import atan2, cos, degrees, pi, sin

from gfx import math3d
from gfx.mesh import QuadBuilder, add_box
from scene.bathymetry import sea_floor_y
from scene.objects import Obj

FISH_COUNT = 80


def make_fish_mesh():
    builder = QuadBuilder()
    add_box(builder, (0.0, 0.0, 0.0), (0.45, 0.18, 0.12))
    builder.quad(((-0.22, 0.0, 0.0), (-0.38, 0.12, 0.0),
                  (-0.38, -0.12, 0.0), (-0.22, 0.0, 0.0)), (0.0, 0.0, 1.0))
    return builder.mesh()


def build_fishes():
    """Fish in the shallow water around the island; one mesh per fish."""
    mesh = make_fish_mesh()
    fish = []

    for index in range(FISH_COUNT):
        angle = 2.0 * pi * index / FISH_COUNT
        radius = 150.0 + (index % 7) * 12.0
        x = radius * cos(angle)
        z = radius * sin(angle)
        y = sea_floor_y(x, z) + 0.35 + (index % 3) * 0.2
        yaw = degrees(atan2(-sin(angle), cos(angle)))
        scale = 0.7 + (index % 5) * 0.08
        model = (math3d.translation(x, y, z)
                 @ math3d.rotation_y(yaw)
                 @ math3d.scaling(scale, scale, scale))
        fish.append(Obj(f"fish {index}", mesh, "fish", model=model))

    return fish

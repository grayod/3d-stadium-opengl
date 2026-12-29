"""The rendered world base: one finite block, nothing infinite below."""

from gfx.mesh import make_box
from scene import layout
from scene.bathymetry import world_bottom_y
from scene.objects import Obj

WORLD_BASE_THICKNESS = 4.0
WORLD_MIN_X = -6000.0
WORLD_MAX_X = layout.APRON_MAX_X
WORLD_MIN_Z = -12000.0
WORLD_MAX_Z = 12000.0


def build_world_base():
    """One big block under sea floor and land; nothing extends below it."""
    bottom = world_bottom_y() - WORLD_BASE_THICKNESS
    top = world_bottom_y()
    width = WORLD_MAX_X - WORLD_MIN_X
    depth = WORLD_MAX_Z - WORLD_MIN_Z
    mesh = make_box(
        center=((WORLD_MIN_X + WORLD_MAX_X) * 0.5, (bottom + top) * 0.5,
                (WORLD_MIN_Z + WORLD_MAX_Z) * 0.5),
        size=(width, top - bottom, depth),
        uv_tile=(16.0, 16.0),
    )
    return [Obj("world base", mesh, "concrete")]

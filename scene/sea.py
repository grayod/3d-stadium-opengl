"""The sea: water surface plus a generated sea floor; nothing under it."""

from gfx.mesh import QuadBuilder, make_plane
from scene import layout
from scene.bathymetry import sea_floor_y
from scene.objects import Obj

# The water reaches past the far plane, so there is no visible edge at the
# horizon. The generated floor only needs to cover the reachable shallows.
SEA_WIDTH = 60000.0
SEA_DEPTH = 120000.0
SEA_FLOOR_WIDTH = 6000.0
SEA_FLOOR_DEPTH = 12000.0
SEA_FLOOR_SEGMENTS = 24


def build_sea():
    """Water from the shoreline out to the horizon, around the island."""
    center = (layout.SHORE_X - SEA_WIDTH * 0.5, layout.SEA_LEVEL, 0.0)
    mesh = make_plane(center, (SEA_WIDTH, SEA_DEPTH))
    return [Obj("sea", mesh, None, kind="water")]


def build_sea_floor():
    """A grid sea floor whose height follows `bathymetry.sea_floor_y`."""
    sea_max_x = layout.SHORE_X
    sea_min_x = layout.SHORE_X - SEA_FLOOR_WIDTH
    sea_min_z = -SEA_FLOOR_DEPTH * 0.5
    sea_max_z = SEA_FLOOR_DEPTH * 0.5
    n = SEA_FLOOR_SEGMENTS

    builder = QuadBuilder()
    for ix in range(n):
        x0 = sea_min_x + (sea_max_x - sea_min_x) * ix / n
        x1 = sea_min_x + (sea_max_x - sea_min_x) * (ix + 1) / n
        for iz in range(n):
            z0 = sea_min_z + (sea_max_z - sea_min_z) * iz / n
            z1 = sea_min_z + (sea_max_z - sea_min_z) * (iz + 1) / n
            y00 = sea_floor_y(x0, z0)
            y10 = sea_floor_y(x1, z0)
            y11 = sea_floor_y(x1, z1)
            y01 = sea_floor_y(x0, z1)
            builder.quad((
                (x0, y00, z0), (x1, y10, z0),
                (x1, y11, z1), (x0, y01, z1),
            ), (0.0, 1.0, 0.0),
                ((x1 - x0) / 8.0, (z1 - z0) / 8.0))

    return [Obj("sea floor", builder.mesh(), "sea_floor")]

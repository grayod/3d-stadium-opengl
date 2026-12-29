"""Ocean bottom shape shared by mesh generation and water transparency.

Water level is fixed; the sea floor moves. Depth = SEA_LEVEL - sea_floor_y.
Around the stadium island and shore it is shallow; farther out it deepens.
"""

from math import hypot

from scene import layout

SHALLOW_DEPTH = 6.5          # metres around the island/shore
DEEP_DEPTH = 80.0            # metres far out
SHALLOW_MARGIN = 30.0        # metres of shallow water before deepening
DEEP_DISTANCE = 900.0        # metres to full depth
ISLAND_RADIUS = min(layout.DECK_HALF_X, layout.DECK_HALF_Z)


def smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def superellipse_factor(x, z):
    n = layout.DECK_ROUNDNESS
    return (abs(x / layout.DECK_HALF_X) ** n
            + abs(z / layout.DECK_HALF_Z) ** n) ** (1.0 / n)


def sea_depth(x, z):
    """Water column thickness in metres; shallow near land, deep farther."""
    if x >= layout.SHORE_X:
        return 0.0

    island_gap = max(0.0, superellipse_factor(x, z) - 1.0) * ISLAND_RADIUS
    shore_gap = max(0.0, layout.SHORE_X - x)
    land_gap = min(island_gap, shore_gap)
    t = smoothstep((land_gap - SHALLOW_MARGIN) / (DEEP_DISTANCE - SHALLOW_MARGIN))
    return SHALLOW_DEPTH + (DEEP_DEPTH - SHALLOW_DEPTH) * t


def sea_floor_y(x, z):
    return layout.SEA_LEVEL - sea_depth(x, z)


def world_bottom_y():
    return min(layout.DECK_WALL_BOTTOM, layout.SEA_LEVEL - DEEP_DEPTH) - 6.0

"""The glass envelope: a twisted, tapered shell with a rounded lip.

The wall is generated as rings of quads. Each ring is a superellipse that
shrinks and rotates as it rises, and the last few rings curl inward to make a
rolled rim instead of a sharp cut edge. Vertical mullions and horizontal
transoms are separate steel meshes, so the glass itself stays one draw call.
"""

from functools import lru_cache
from math import cos, hypot, pi, sin

import numpy as np

from gfx.mesh import QuadBuilder, add_box
from gfx.shapes import perimeter_ring, ring_length
from scene import layout
from scene.objects import Obj
from scene.tunnel import in_tunnel_quad

GLASS_TILE = 6.0
STRAIGHT_TILT = 0.47          # how far the wall's normal leans up
CANOPY_MARGIN = 2             # extra ring points beyond the opening


# ---------------------------------------------------------------- profile
@lru_cache(maxsize=1)
def shell_profile():
    """(height above deck, inset, radial weight, vertical weight) per ring."""
    profile = [(height, 0.0, 1.0, STRAIGHT_TILT)
               for height in layout.SHELL_STRAIGHT_LEVELS]

    base = layout.SHELL_HEIGHT - layout.SHELL_RIM_HEIGHT
    for step in range(1, layout.SHELL_RIM_STEPS + 1):
        theta = 0.5 * pi * step / layout.SHELL_RIM_STEPS
        profile.append((
            base + layout.SHELL_RIM_HEIGHT * sin(theta),
            layout.SHELL_RIM_INSET * (1.0 - cos(theta)),
            cos(theta),
            STRAIGHT_TILT + (1.0 - STRAIGHT_TILT) * sin(theta),
        ))
    return tuple(profile)


def make_shell_ring(height, inset=0.0):
    """Ring of points at a height above the deck, optionally pulled inward."""
    t = height / layout.SHELL_HEIGHT
    half_x = (layout.SHELL_BASE_HALF_X
              + (layout.SHELL_TOP_HALF_X - layout.SHELL_BASE_HALF_X) * t)
    half_z = (layout.SHELL_BASE_HALF_Z
              + (layout.SHELL_TOP_HALF_Z - layout.SHELL_BASE_HALF_Z) * t)
    twist = layout.SHELL_TWIST_DEGREES * t

    points = perimeter_ring(half_x - inset, half_z - inset,
                            layout.SHELL_ROUNDNESS,
                            layout.SHELL_SEGMENTS, twist, phase=pi)
    return points, layout.Y_DECK + height


@lru_cache(maxsize=None)
def shell_ring(level):
    height, inset, radial, vertical = shell_profile()[level]
    points, y = make_shell_ring(height, inset)
    return points, y, radial, vertical


def shell_ring_at(y, inset=0.0):
    """Ring at an absolute height; used by the roof and the canopy."""
    points, _ = make_shell_ring(y - layout.Y_DECK, inset)
    return points, y


def ring_normals(points, radial_weight, vertical):
    radii = np.linalg.norm(points, axis=1)
    normals = np.empty((len(points), 3), dtype=np.float64)
    normals[:, 0] = points[:, 0] / radii * radial_weight
    normals[:, 1] = vertical
    normals[:, 2] = points[:, 1] / radii * radial_weight
    lengths = np.linalg.norm(normals, axis=1)
    return normals / lengths[:, None]


# ---------------------------------------------------------------- gate
@lru_cache(maxsize=1)
def gate_range():
    """First and last ring point of the entrance opening."""
    points, _, _, _ = shell_ring(0)
    inside = [index for index in range(len(points))
              if points[index, 0] > 0.0
              and abs(points[index, 1]) < layout.GATE_HALF_WIDTH]
    if not inside:
        return 0, 0
    return min(inside), max(inside)


def gate_top():
    return layout.Y_DECK + layout.GATE_HEIGHT


def gate_indices(margin):
    """Ring indices across the entrance, widened by `margin` on each side."""
    points, _, _, _ = shell_ring(0)
    first, last = gate_range()
    count = len(points)
    return [index % count for index in range(first - margin, last + margin + 1)]


def below_gate(y):
    return y <= gate_top() + 1e-6


# ---------------------------------------------------------------- glass
def build_glass_shell():
    """The transparent wall, one mesh for the whole envelope."""
    builder = QuadBuilder()
    builder.cut = in_tunnel_quad
    first, last = gate_range()

    for level in range(len(shell_profile()) - 1):
        lower, y0, radial0, vertical0 = shell_ring(level)
        upper, y1, radial1, vertical1 = shell_ring(level + 1)
        normal0 = ring_normals(lower, radial0, vertical0)
        normal1 = ring_normals(upper, radial1, vertical1)

        for index in range(len(lower)):
            if below_gate(y1) and first <= index < last:
                continue

            following = (index + 1) % len(lower)
            normal = normal0[index] + normal0[following] \
                + normal1[index] + normal1[following]
            normal = normal / np.linalg.norm(normal)

            segment = hypot(lower[following, 0] - lower[index, 0],
                            lower[following, 1] - lower[index, 1])
            builder.quad((
                (lower[index, 0], y0, lower[index, 1]),
                (lower[following, 0], y0, lower[following, 1]),
                (upper[following, 0], y1, upper[following, 1]),
                (upper[index, 0], y1, upper[index, 1]),
            ), tuple(normal), (segment / GLASS_TILE, (y1 - y0) / GLASS_TILE))

    return [Obj("glass shell", builder.mesh(), "glass", kind="glass")]


# ---------------------------------------------------------------- steel
def build_shell_mullions():
    """Vertical mullions and the horizontal transoms between the glass panes."""
    builder = QuadBuilder()
    builder.cut = in_tunnel_quad
    add_mullions(builder)
    add_transoms(builder)
    add_plinth(builder)
    add_rim_cap(builder)
    return [Obj("shell mullions", builder.mesh(), "mullion")]


def mullion_indices():
    base, _, _, _ = shell_ring(0)
    count = max(4, round(ring_length(base) / layout.MULLION_SPACING))
    step = max(1, len(base) // count)
    return list(range(0, len(base), step))


def add_mullions(builder):
    first, last = gate_range()
    levels = len(shell_profile())

    for index in mullion_indices():
        for level in range(levels - 1):
            lower, y0, _, _ = shell_ring(level)
            upper, y1, _, _ = shell_ring(level + 1)
            if below_gate(y1) and first <= index <= last:
                continue
            add_mullion_piece(builder, lower, y0, upper, y1, index)


def add_mullion_piece(builder, lower, y0, upper, y1, index):
    count = len(lower)
    following = (index + 1) % count
    previous = (index - 1) % count

    tangent0 = unit_2d(lower[following] - lower[previous])
    tangent1 = unit_2d(upper[following] - upper[previous])
    radial0 = unit_2d(lower[index])
    radial1 = unit_2d(upper[index])

    half_width = layout.MULLION_WIDTH * 0.5
    half_depth = layout.MULLION_DEPTH * 0.5

    a = tube_corners(lower[index], y0, tangent0, radial0,
                     half_width, half_depth)
    b = tube_corners(upper[index], y1, tangent1, radial1,
                     half_width, half_depth)
    add_tube(builder, a, b, radial0, tangent0)


def tube_corners(point, y, tangent, radial, half_width, half_depth):
    # The tube's inner face sits 3 cm behind the glass, so the two never
    # share a depth value and cannot flicker.
    centre = (point[0] + radial[0] * (half_depth - 0.03), y,
              point[1] + radial[1] * (half_depth - 0.03))
    tx, tz = tangent[0] * half_width, tangent[1] * half_width
    rx, rz = radial[0] * half_depth, radial[1] * half_depth
    return (
        (centre[0] - tx - rx, y, centre[2] - tz - rz),
        (centre[0] + tx - rx, y, centre[2] + tz - rz),
        (centre[0] + tx + rx, y, centre[2] + tz + rz),
        (centre[0] - tx + rx, y, centre[2] - tz + rz),
    )


def add_tube(builder, a, b, radial, tangent):
    radial_normal = (radial[0], 0.0, radial[1])
    tangent_normal = (tangent[0], 0.0, tangent[1])

    builder.quad((a[2], a[3], b[3], b[2]), radial_normal)
    builder.quad((a[0], a[1], b[1], b[0]),
                 (-radial_normal[0], 0.0, -radial_normal[2]))
    builder.quad((a[1], a[2], b[2], b[1]), tangent_normal)
    builder.quad((a[3], a[0], b[0], b[3]),
                 (-tangent_normal[0], 0.0, -tangent_normal[2]))


def add_transoms(builder):
    first, last = gate_range()
    levels = len(shell_profile())

    for level in range(1, levels):
        points, y, radial_weight, vertical = shell_ring(level)
        normals = ring_normals(points, radial_weight, vertical)
        add_band(builder, points, y, layout.TRANSOM_HEIGHT,
                 layout.TRANSOM_DEPTH, normals,
                 skip=lambda index: below_gate(y) and first <= index < last,
                 cap_top=True, cap_bottom=True)


def add_plinth(builder):
    first, last = gate_range()
    points, y, radial_weight, vertical = shell_ring(0)
    normals = ring_normals(points, radial_weight, vertical)
    add_band(builder, points, y, layout.PLINTH_HEIGHT,
             layout.PLINTH_DEPTH, normals,
             skip=lambda index: first <= index < last,
             cap_top=True)


def add_rim_cap(builder):
    points, y, radial_weight, vertical = shell_ring(len(shell_profile()) - 1)
    normals = ring_normals(points, radial_weight, vertical)
    add_band(builder, points, y - 0.30, 0.30, 0.20, normals,
             cap_top=True, cap_bottom=True)


def add_band(builder, points, y, height, depth, normals,
             skip=None, cap_top=False, cap_bottom=False):
    count = len(points)

    for index in range(count):
        if skip is not None and skip(index):
            continue
        following = (index + 1) % count

        radial = unit_2d(points[index])
        following_radial = unit_2d(points[following])
        start = (points[index, 0] + radial[0] * depth, y,
                 points[index, 1] + radial[1] * depth)
        end = (points[following, 0] + following_radial[0] * depth, y,
               points[following, 1] + following_radial[1] * depth)

        normal = normals[index] + normals[following]
        normal = normal / np.linalg.norm(normal)

        outward = (
            start,
            end,
            (end[0], y + height, end[2]),
            (start[0], y + height, start[2]),
        )
        builder.quad(outward, tuple(normal))

        if cap_top:
            builder.quad((
                (points[index, 0], y + height, points[index, 1]),
                (points[following, 0], y + height, points[following, 1]),
                (end[0], y + height, end[2]),
                (start[0], y + height, start[2]),
            ), (0.0, 1.0, 0.0))

        if cap_bottom:
            builder.quad((
                (points[index, 0], y, points[index, 1]),
                (start[0], y, start[2]),
                (end[0], y, end[2]),
                (points[following, 0], y, points[following, 1]),
            ), (0.0, -1.0, 0.0))


# ---------------------------------------------------------------- gate
def build_gate_frame():
    """A steel portal around the opening, plus the lintel above it."""
    builder = QuadBuilder()
    first, last = gate_range()

    for index in (first, last):
        for level in range(len(shell_profile()) - 1):
            lower, y0, _, _ = shell_ring(level)
            upper, y1, _, _ = shell_ring(level + 1)
            if not below_gate(y1):
                break
            add_gate_post_piece(builder, lower, y0, upper, y1, index)

    points, y, radial_weight, vertical = shell_ring(2)
    normals = ring_normals(points, radial_weight, vertical)
    add_band(builder, points, y, layout.GATE_LINTEL, layout.GATE_POST_DEPTH,
             normals, skip=lambda index: not (first <= index < last),
             cap_bottom=True)

    return [Obj("gate frame", builder.mesh(), "mullion")]


def add_gate_post_piece(builder, lower, y0, upper, y1, index):
    count = len(lower)
    following = (index + 1) % count
    previous = (index - 1) % count

    tangent0 = unit_2d(lower[following] - lower[previous])
    tangent1 = unit_2d(upper[following] - upper[previous])
    radial0 = unit_2d(lower[index])
    radial1 = unit_2d(upper[index])

    a = tube_corners(lower[index], y0, tangent0, radial0,
                     layout.GATE_POST * 0.5, layout.GATE_POST_DEPTH * 0.5)
    b = tube_corners(upper[index], y1, tangent1, radial1,
                     layout.GATE_POST * 0.5, layout.GATE_POST_DEPTH * 0.5)
    add_tube(builder, a, b, radial0, tangent0)


def build_gate_canopy():
    """Flat steel canopy over the entrance, attached to the curved glass.

    The inner edge follows the wall at canopy height, so the slab genuinely
    meets the envelope instead of clipping through it; the front edge is a
    straight chord. Two columns carry the front corners.
    """
    points, y = shell_ring_at(layout.Y_DECK + layout.CANOPY_HEIGHT)
    indices = gate_indices(CANOPY_MARGIN)
    inner = [(float(points[index, 0]), float(points[index, 1]))
             for index in indices]

    front_x = max(point[0] for point in inner) + layout.CANOPY_DEPTH
    front = [(front_x, point[1]) for point in inner]

    builder = QuadBuilder()
    add_canopy_slab(builder, inner, front, y)
    add_canopy_edges(builder, inner, front, y)
    add_canopy_columns(builder, front_x, inner[0][1], inner[-1][1], y)
    return [Obj("gate canopy", builder.mesh(), "steel")]


def add_canopy_slab(builder, inner, front, y):
    low = y - layout.CANOPY_THICKNESS
    for index in range(len(inner) - 1):
        builder.quad((
            (front[index][0], y, front[index][1]),
            (front[index + 1][0], y, front[index + 1][1]),
            (inner[index + 1][0], y, inner[index + 1][1]),
            (inner[index][0], y, inner[index][1]),
        ), (0.0, 1.0, 0.0))

        builder.quad((
            (inner[index][0], low, inner[index][1]),
            (inner[index + 1][0], low, inner[index + 1][1]),
            (front[index + 1][0], low, front[index + 1][1]),
            (front[index][0], low, front[index][1]),
        ), (0.0, -1.0, 0.0))


def add_canopy_edges(builder, inner, front, y):
    low = y - layout.CANOPY_THICKNESS
    front_x = front[0][0]

    builder.quad((
        (front_x, low, front[0][1]),
        (front_x, low, front[-1][1]),
        (front_x, y, front[-1][1]),
        (front_x, y, front[0][1]),
    ), (1.0, 0.0, 0.0))

    for point, inner_point, normal in (
        (front[0], inner[0], (0.0, 0.0, -1.0)),
        (front[-1], inner[-1], (0.0, 0.0, 1.0)),
    ):
        builder.quad((
            (inner_point[0], low, point[1]),
            (point[0], low, point[1]),
            (point[0], y, point[1]),
            (inner_point[0], y, point[1]),
        ), normal)


def add_canopy_columns(builder, front_x, start_z, end_z, y):
    bottom = layout.Y_DECK
    top = y - layout.CANOPY_THICKNESS
    x = front_x - 0.8

    for z in (start_z + 0.6, end_z - 0.6):
        add_box(builder,
                (x, (bottom + top) * 0.5, z),
                (0.38, top - bottom, 0.38), (2.0, 2.0))


# ---------------------------------------------------------------- helpers
def unit_2d(vector):
    length = hypot(float(vector[0]), float(vector[1]))
    if length < 1e-9:
        return 1.0, 0.0
    return float(vector[0]) / length, float(vector[1]) / length

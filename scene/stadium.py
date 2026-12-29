"""The bowl itself: terraces, seats, roof, floodlights, goals and boards.

Every dimension comes from scene/layout.py. The glass envelope lives in
scene/shell.py; this file only builds what stands inside it.
"""

from dataclasses import dataclass
from math import atan2, degrees, hypot, inf, pi

import numpy as np

from gfx import math3d
from gfx.mesh import InstancedMesh, Mesh, QuadBuilder, add_box, quad_normal
from gfx.shapes import resample_closed, ring_length, rounded_rectangle_ring
from scene import layout
from scene.objects import Obj
from scene.shell import shell_ring_at
from scene.tunnel import (in_tunnel, in_tunnel_quad, in_tunnel_xz,
                          tunnel_across, tunnel_active, tunnel_axis,
                          tunnel_front, tunnel_point, tunnel_sign)


@dataclass(frozen=True)
class StandFrame:
    name: str
    to_world: object        # (u, v, y) -> (x, y, z)
    outward: tuple          # unit vector pointing away from the pitch


def stand_frames():
    """The four straight sides, each with the pitch to its inner side.

    Only the straight runs are described here; the rounded corners are built
    from `bowl_ring`, so nothing overlaps at the corners any more. The straight
    part of a side runs from -corner_z to +corner_z (or -corner_x to +corner_x
    behind the goals).
    """
    return (
        StandFrame("east",
                   lambda u, v, y: (layout.STAND_FRONT_X + v, y, u),
                   (1.0, 0.0, 0.0)),
        StandFrame("west",
                   lambda u, v, y: (-layout.STAND_FRONT_X - v, y, u),
                   (-1.0, 0.0, 0.0)),
        StandFrame("north",
                   lambda u, v, y: (u, y, layout.STAND_FRONT_Z + v),
                   (0.0, 0.0, 1.0)),
        StandFrame("south",
                   lambda u, v, y: (u, y, -layout.STAND_FRONT_Z - v),
                   (0.0, 0.0, -1.0)),
    )


def inward(frame):
    return tuple(-component for component in frame.outward)


# ---------------------------------------------------------------- terraces
# The bowl is one continuous rounded ring, not four straight stands glued
# together at the corners. Each row is the front barrier outline pushed
# outward by one row depth; the corners grow into quarter-circle arcs, so the
# terraces, stairs and seats all share the same oval.
BOWL_CORNER_RADIUS = 8.0         # rounded front corners, growing with each row
BOWL_QUAD_LENGTH = 2.0           # target length of one terrace quad, metres


def _bowl_segments(length):
    return max(4, int(round(length / BOWL_QUAD_LENGTH)))


BOWL_SIDE_SEGMENTS = _bowl_segments(
    2.0 * (layout.STAND_FRONT_Z - BOWL_CORNER_RADIUS))
BOWL_END_SEGMENTS = _bowl_segments(
    2.0 * (layout.STAND_FRONT_X - BOWL_CORNER_RADIUS))
BOWL_CORNER_SEGMENTS = _bowl_segments(
    pi * 0.5 * (BOWL_CORNER_RADIUS + layout.STAND_BACK_DIST))


def bowl_ring(v):
    """Front-barrier outline pushed `v` metres outward, as (x, z) points."""
    return rounded_rectangle_ring(layout.STAND_FRONT_X + v,
                                  layout.STAND_FRONT_Z + v,
                                  BOWL_CORNER_RADIUS + v,
                                  BOWL_SIDE_SEGMENTS, BOWL_END_SEGMENTS,
                                  BOWL_CORNER_SEGMENTS)


def ring_outward(p0, p1):
    """Unit normal pointing away from the pitch for one ring segment."""
    dx = float(p1[0] - p0[0])
    dz = float(p1[1] - p0[1])
    length = hypot(dx, dz)
    if length < 1e-9:
        return (1.0, 0.0, 0.0)
    return (dz / length, 0.0, -dx / length)


def build_stand_bowl():
    """The concrete steps of the whole bowl, in one mesh."""
    builder = QuadBuilder()
    builder.cut = in_tunnel_quad
    add_bowl_barrier(builder)
    add_bowl_steps(builder)
    add_bowl_back_wall(builder)
    return [Obj("stand terraces", builder.mesh(), "concrete")]


def add_bowl_barrier(builder):
    base = layout.STAND_BASE_Y
    top = base + layout.FRONT_BARRIER
    ring = bowl_ring(0.0)
    tile = layout.TILE_CONCRETE

    for index in range(len(ring)):
        p0 = ring[index]
        p1 = ring[(index + 1) % len(ring)]
        span = hypot(p1[0] - p0[0], p1[1] - p0[1])
        inward = tuple(-component for component in ring_outward(p0, p1))
        builder.quad((
            (p0[0], base, p0[1]),
            (p0[0], top, p0[1]),
            (p1[0], top, p1[1]),
            (p1[0], base, p1[1]),
        ), inward, (span / tile, layout.FRONT_BARRIER / tile))


def add_bowl_steps(builder):
    base = layout.STAND_BASE_Y
    barrier_top = base + layout.FRONT_BARRIER
    depth = layout.ROW_DEPTH
    rise = layout.ROW_RISE
    tile = layout.TILE_CONCRETE
    count = len(bowl_ring(0.0))

    for row in range(layout.STAND_ROWS):
        v0 = row * depth
        y0 = barrier_top + row * rise
        front = bowl_ring(v0)
        back = bowl_ring(v0 + depth)

        for index in range(count):
            following = (index + 1) % count
            p0, p1 = front[index], front[following]
            q0, q1 = back[index], back[following]
            span = hypot(p1[0] - p0[0], p1[1] - p0[1])

            builder.quad((
                (p0[0], y0, p0[1]),
                (p1[0], y0, p1[1]),
                (q1[0], y0, q1[1]),
                (q0[0], y0, q0[1]),
            ), (0.0, 1.0, 0.0), (span / tile, depth / tile))

            if row > 0:
                inward = tuple(-component for component in ring_outward(p0, p1))
                builder.quad((
                    (p0[0], y0 - rise, p0[1]),
                    (p0[0], y0, p0[1]),
                    (p1[0], y0, p1[1]),
                    (p1[0], y0 - rise, p1[1]),
                ), inward, (span / tile, rise / tile))


def add_bowl_back_wall(builder):
    base = layout.STAND_BASE_Y
    top = (base + layout.FRONT_BARRIER
           + (layout.STAND_ROWS - 1) * layout.ROW_RISE)
    ring = bowl_ring(layout.STAND_BACK_DIST)
    tile = layout.TILE_CONCRETE
    tunnel_top = layout.TUNNEL_FLOOR_Y + layout.TUNNEL_HEIGHT

    for index in range(len(ring)):
        p0 = ring[index]
        p1 = ring[(index + 1) % len(ring)]
        centre = ((p0[0] + p1[0]) * 0.5, 0.0, (p0[1] + p1[1]) * 0.5)

        if in_tunnel_xz(centre):
            # Leave the corridor open through the back wall; only the piece
            # above the soffit survives.
            add_back_wall_piece(builder, p0, p1, base, tunnel_top, tile)
            add_back_wall_piece(builder, p0, p1, tunnel_top, top, tile)
        else:
            add_back_wall_piece(builder, p0, p1, base, top, tile)


def add_back_wall_piece(builder, p0, p1, bottom, top, tile):
    if top - bottom <= 1e-6:
        return
    span = hypot(p1[0] - p0[0], p1[1] - p0[1])
    builder.quad((
        (p0[0], bottom, p0[1]),
        (p1[0], bottom, p1[1]),
        (p1[0], top, p1[1]),
        (p0[0], top, p0[1]),
    ), ring_outward(p0, p1), (span / tile, (top - bottom) / tile))


# ---------------------------------------------------------------- seats
# The download is a 5,072-triangle school chair. Repeated 23,000 times that is
# 116 million triangles, which this laptop cannot draw, so the mesh below is
# the same chair reduced to its silhouette: the profile of SchoolChair_01
# (backrest, seat pan, front lip) swept across the width with smooth normals,
# plus the cross-shaped mounting post of a stadia seat.
CHAIR_WIDTH_SCALE = 0.90         # 0.484 m shell -> 0.44 m wide seat
CHAIR_HEIGHT_SCALE = 0.80        # 1.004 m model -> 0.80 m tall back
CHAIR_TREAD_OFFSET = 0.58        # backrest 5 cm clear of the riser behind
CHAIR_WHITE = (1.0, 1.0, 1.0)   # retained; seats no longer use it
CHAIR_RED = (0.78, 0.05, 0.07)
CHAIR_BLACK = (0.05, 0.05, 0.06)

# 2 red + 2 black: red on these two sides, black on the other two.
RED_SIDES = frozenset(("east", "north"))

# Aisles so there is a way through the seating, not chairs everywhere.
SEATS_PER_GROUP = 8          # chairs in a section between horizontal aisles
HORIZONTAL_AISLE = 1         # empty chairs across a row (horizontal aisle)
LONG_SIDE_AISLES = 3         # aisles up each long straight (east/west)
CURVED_AISLES = 2            # aisles up each curved corner
END_AISLES = 1               # aisles up each short end stand
CHAIR_UV_PATCH = (0.175, 0.775, 0.050)   # flat blue plastic in the atlas

# (z, y, half width) traced from the model: +Z is the front of the chair.
CHAIR_PROFILE = (
    (-0.245, 1.004, 0.152),      # top of the backrest
    (-0.195, 0.640, 0.225),      # middle of the backrest
    (-0.155, 0.505, 0.242),      # base of the backrest, back of the seat
    (0.330, 0.462, 0.232),       # seat pan and front lip
)


def build_seats():
    """One continuous oval seat ring, split into one mesh per bowl side.

    Colour is per side (2 red + 2 black), never alternating chair by chair.
    Separate objects also let the frustum cull the sides behind the camera.
    """
    vertices, indices = chair_geometry()
    seats = []
    for side, colour, matrices in oval_seat_instances():
        mesh = InstancedMesh(vertices, indices, matrices)
        seat = Obj(f"stadium seats {side}", mesh, "seat",
                   kind="lit_instanced", model=math3d.identity())
        seat.tint = colour
        seats.append(seat)
    return seats


def oval_seat_instances():
    """Continuous rounded-bowl seat ring, grouped by side.

    Returns [(side, tint, instance matrices), ...]. Colour is per side,
    never per chair. Aisles are placed PER SECTION (a long straight or a
    curved corner), not by a global chair index, so a gap stays straight up
    the stand and is never diagonal on the curve:

      * long straights: LONG_SIDE_AISLES aisles each
      * curved corners: CURVED_AISLES aisles each
      * short ends:     END_AISLES aisles each
      * across a row:   SEATS_PER_GROUP + HORIZONTAL_AISLE pattern
    """
    by_side = {"east": [], "west": [], "north": [], "south": []}
    base = layout.STAND_BASE_Y + layout.FRONT_BARRIER

    for row in range(layout.STAND_ROWS):
        v = row * layout.ROW_DEPTH + CHAIR_TREAD_OFFSET
        y = base + row * layout.ROW_RISE

        for kind, section in _seat_sections(v):
            count = max(1, int(ring_length(section, closed=False) / layout.SEAT_PITCH))
            n_vertical = (LONG_SIDE_AISLES if kind == "long"
                          else CURVED_AISLES if kind == "curved"
                          else END_AISLES)
            empties = _vertical_empties(count, n_vertical)
            samples = _sample_open(section, count)
            n = len(samples)
            period = SEATS_PER_GROUP + HORIZONTAL_AISLE

            for index in range(n):
                x = float(samples[index][0])
                z = float(samples[index][1])
                # Clamp at the section ends instead of wrapping: wrapping
                # would measure a chord across the whole section and point
                # the chair (and its colour) at the wrong stand.
                before = samples[max(index - 1, 0)]
                after = samples[min(index + 1, n - 1)]
                if n == 1:
                    before = after = samples[0]
                outward = ring_outward(before, after)
                inward = (-outward[0], 0.0, -outward[2])
                centre = (x, y, z)
                if seat_in_tunnel(centre):
                    continue

                if index in empties or (index % period) >= SEATS_PER_GROUP:
                    continue                          # aisle: a way through
                matrix = seat_matrix(centre, inward)
                by_side[_seat_side(outward)].append(matrix)

    groups = []
    for side in ("east", "north", "west", "south"):
        tint = CHAIR_RED if side in RED_SIDES else CHAIR_BLACK
        matrices = np.asarray(by_side[side], dtype=np.float32).reshape(-1, 4, 4)
        groups.append((side, tint, matrices))
    return groups


def _seat_sections(v):
    """Split a bowl ring into 8 sections: 4 straights + 4 curved corners.

    Returns (kind, points) with kind in "long" / "curved" / "end". `index`
    restarts every row; straights have constant length across rows so their
    aisles line up exactly, curved corners line up angularly.
    """
    ring = bowl_ring(v)
    long = BOWL_SIDE_SEGMENTS
    end = BOWL_END_SEGMENTS
    corner = BOWL_CORNER_SEGMENTS
    order = (("long", long), ("curved", corner), ("end", end),
             ("curved", corner), ("long", long), ("curved", corner),
             ("end", end), ("curved", corner))
    sections = []
    start = 0
    for kind, length in order:
        sections.append((kind, ring[start:start + length]))
        start += length
    return sections


def _sample_open(points, count):
    """`count` points spaced evenly by arc length along an open polyline."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) == 0:
        return points.reshape(0, 2)
    if len(points) == 1 or count <= 1:
        return points[:1].repeat(max(1, count), axis=0)
    following = points[1:]
    steps = np.linalg.norm(following - points[:-1], axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(steps)])
    total = float(cumulative[-1])
    if total < 1e-9:
        return points[:1].repeat(count, axis=0)
    targets = np.linspace(0.0, total, count, endpoint=False)
    index = np.clip(np.searchsorted(cumulative, targets, side="right") - 1,
                    0, len(points) - 2)
    fraction = (targets - cumulative[index]) / np.maximum(steps[index], 1e-9)
    return points[index] + (following[index] - points[index]) * fraction[:, None]


def _vertical_empties(count, n_vertical):
    """Chair indices to leave empty to form `n_vertical` aisles in a section."""
    n_vertical = max(0, min(n_vertical, count - 1))
    if n_vertical == 0:
        return frozenset()
    return frozenset(int(round((k + 1) * count / (n_vertical + 1))) - 1
                     for k in range(n_vertical))


def _seat_side(outward):
    """Which of the four bowl sides a seat faces away from."""
    ox, oz = outward[0], outward[2]
    if abs(ox) >= abs(oz):
        return "east" if ox > 0.0 else "west"
    return "north" if oz > 0.0 else "south"


def seat_matrix(centre, inward):
    yaw = degrees(atan2(inward[0], inward[2]))
    block = (math3d.rotation_y(yaw)
             @ math3d.scaling(CHAIR_WIDTH_SCALE, CHAIR_HEIGHT_SCALE,
                              CHAIR_WIDTH_SCALE))
    matrix = np.identity(4, dtype=np.float32)
    matrix[:3, :3] = block[:3, :3]
    matrix[:3, 3] = np.asarray(centre, dtype=np.float32)
    matrix[3, 3] = 1.0
    return matrix


def seat_in_tunnel(centre):
    """True when a chair's footprint reaches into the corridor.

    The base height is tested exactly, so the rows above the cut keep their
    seats; only the width is widened to cover both edges of the chair.
    """
    half = layout.SEAT_WIDTH * 0.5
    for offset in (-half, 0.0, half):
        point = list(centre)
        point[tunnel_across()] += offset
        if in_tunnel(point):
            return True
    return False


def chair_geometry():
    """Vertices and indices of the low-poly chair, in model space."""
    vertices = []
    indices = []
    normals = chair_profile_normals()
    u0, v0, patch = CHAIR_UV_PATCH
    last = len(CHAIR_PROFILE) - 1

    for row, (z, y, half) in enumerate(CHAIR_PROFILE):
        normal = normals[row]
        v = v0 + patch * row / last
        # Two columns are enough: the profile is linear across the width, so
        # the middle column was geometrically redundant and cost 6 triangles.
        for column, side in enumerate((-1.0, 1.0)):
            vertices.extend((
                side * half, y, z,
                normal[0], normal[1], normal[2],
                u0 + patch * column, v,
            ))

    for row in range(last):
        top_left = row * 2
        bottom_left = (row + 1) * 2
        indices.extend((top_left, bottom_left, bottom_left + 1,
                        top_left, bottom_left + 1, top_left + 1))

    add_chair_post(vertices, indices, u0, v0, patch)
    return vertices, indices


def chair_profile_normals():
    """One normal per profile point, from the tangent of its neighbours."""
    normals = []
    last = len(CHAIR_PROFILE) - 1
    for index in range(last + 1):
        before = CHAIR_PROFILE[max(index - 1, 0)]
        after = CHAIR_PROFILE[min(index + 1, last)]
        dz = after[0] - before[0]
        dy = after[1] - before[1]
        length = hypot(dy, dz)
        normals.append((0.0, dz / length, -dy / length))
    return normals


def chair_profile_y(z):
    """Height of the shell at a point along the seat pan."""
    for index in range(len(CHAIR_PROFILE) - 1):
        z0, y0, _ = CHAIR_PROFILE[index]
        z1, y1, _ = CHAIR_PROFILE[index + 1]
        if z0 <= z <= z1:
            return y0 + (y1 - y0) * (z - z0) / (z1 - z0)
    return CHAIR_PROFILE[-1][1]


def add_chair_post(vertices, indices, u0, v0, patch):
    """Two crossed plates under the seat, standing on the tread."""
    z = 0.10
    seat_y = chair_profile_y(z) - 0.005
    for normal, corners in (
        ((0.0, 0.0, 1.0), ((-0.075, 0.0, z), (0.075, 0.0, z),
                           (0.075, seat_y, z), (-0.075, seat_y, z))),
        ((1.0, 0.0, 0.0), ((0.0, 0.0, z - 0.09), (0.0, 0.0, z + 0.09),
                           (0.0, seat_y, z + 0.09), (0.0, seat_y, z - 0.09))),
    ):
        base = len(vertices) // 8
        for index, corner in enumerate(corners):
            vertices.extend((*corner, *normal,
                             u0 + patch * (index % 2) * 0.5,
                             v0 + patch * (index // 2) * 0.5))
        indices.extend((base, base + 1, base + 2, base, base + 2, base + 3))


# ---------------------------------------------------------------- roof
def build_roof():
    """A ring roof from the pitch opening out to the glass, plus its columns."""
    builder = QuadBuilder()
    add_roof_ring(builder)
    add_roof_columns(builder)
    return [Obj("stadium roof", builder.mesh(), "steel")]


def add_roof_ring(builder):
    outer, outer_y = shell_ring_at(layout.ROOF_OUTER_Y, layout.ROOF_INSET)
    inner_y = layout.ROOF_INNER_Y
    thickness = layout.ROOF_THICKNESS
    count = len(outer)
    tile = 4.0

    for index in range(count):
        following = (index + 1) % count
        inner = rectangle_ray(outer[index],
                              layout.ROOF_INNER_HALF_X,
                              layout.ROOF_INNER_HALF_Z)
        next_inner = rectangle_ray(outer[following],
                                   layout.ROOF_INNER_HALF_X,
                                   layout.ROOF_INNER_HALF_Z)

        top = (
            (inner[0], inner_y, inner[1]),
            (next_inner[0], inner_y, next_inner[1]),
            (outer[following, 0], outer_y, outer[following, 1]),
            (outer[index, 0], outer_y, outer[index, 1]),
        )
        normal = sky_normal(top)
        span = abs(outer[index, 0] - inner[0]) + abs(outer[index, 1] - inner[1])
        builder.quad(top, normal, (tile_span(outer, index, tile),
                                   span / tile))

        builder.quad((
            (inner[0], inner_y - thickness, inner[1]),
            (next_inner[0], inner_y - thickness, next_inner[1]),
            (outer[following, 0], outer_y - thickness, outer[following, 1]),
            (outer[index, 0], outer_y - thickness, outer[index, 1]),
        ), tuple(-component for component in normal),
            (tile_span(outer, index, tile), span / tile))

        add_roof_fascia(builder, inner, next_inner, inner_y, thickness)
        add_roof_outer_edge(builder, outer, index, following,
                            outer_y, thickness)


def tile_span(points, index, tile):
    following = (index + 1) % len(points)
    length = np.linalg.norm(points[following] - points[index])
    return length / tile


def add_roof_fascia(builder, inner, next_inner, inner_y, thickness):
    """The inner edge, facing the pitch."""
    midpoint = ((inner[0] + next_inner[0]) * 0.5,
                (inner[1] + next_inner[1]) * 0.5)
    length = np.hypot(midpoint[0], midpoint[1])
    normal = (-midpoint[0] / length, 0.0, -midpoint[1] / length)

    builder.quad((
        (inner[0], inner_y - thickness, inner[1]),
        (next_inner[0], inner_y - thickness, next_inner[1]),
        (next_inner[0], inner_y, next_inner[1]),
        (inner[0], inner_y, inner[1]),
    ), normal)


def add_roof_outer_edge(builder, outer, index, following,
                        outer_y, thickness):
    """A shallow skirt where the roof meets the glass."""
    start = outer[index]
    end = outer[following]
    length = np.hypot(end[0] - start[0], end[1] - start[1])
    if length < 1e-6:
        return
    normal = ((end[1] - start[1]) / length, 0.0,
              -(end[0] - start[0]) / length)

    builder.quad((
        (start[0], outer_y - thickness, start[1]),
        (end[0], outer_y - thickness, end[1]),
        (end[0], outer_y, end[1]),
        (start[0], outer_y, start[1]),
    ), normal)


def rectangle_ray(point, half_x, half_z):
    """Where the ray from the origin through `point` meets the rectangle."""
    x, z = float(point[0]), float(point[1])
    scale = inf
    if abs(x) > 1e-9:
        scale = min(scale, half_x / abs(x))
    if abs(z) > 1e-9:
        scale = min(scale, half_z / abs(z))
    return x * scale, z * scale


def sky_normal(corners):
    """Quad normal with a guaranteed upward component."""
    normal = quad_normal(corners)
    if normal[1] < 0.0:
        return tuple(-component for component in normal)
    return normal


def add_roof_columns(builder):
    """Steel columns at the back of the bowl, carrying the roof."""
    bottom = layout.Y_DECK
    for x, z in roof_column_points():
        top = roof_height_at(x, z) - layout.ROOF_THICKNESS
        add_box(builder,
                (x, (bottom + top) * 0.5, z),
                (0.60, top - bottom, 0.60), (2.0, 2.0))


def roof_column_points():
    """One (x, z) per column, spaced round the back of the rounded bowl."""
    back = bowl_ring(layout.STAND_BACK_DIST + 0.9)
    count = max(8, int(ring_length(back) / 12.0))
    return [(float(point[0]), float(point[1]))
            for point in resample_closed(back, count)]


def roof_scales(x, z):
    """Outer and inner radial scales: > 1 is inside that footprint."""
    t = (layout.ROOF_OUTER_Y - layout.Y_DECK) / layout.SHELL_HEIGHT
    half_x = (layout.SHELL_BASE_HALF_X
              + (layout.SHELL_TOP_HALF_X - layout.SHELL_BASE_HALF_X) * t
              - layout.ROOF_INSET)
    half_z = (layout.SHELL_BASE_HALF_Z
              + (layout.SHELL_TOP_HALF_Z - layout.SHELL_BASE_HALF_Z) * t
              - layout.ROOF_INSET)

    exponent = layout.SHELL_ROUNDNESS
    if abs(x) < 1e-9 and abs(z) < 1e-9:
        outer_scale = inf
    else:
        outer_scale = (abs(x / half_x) ** exponent
                       + abs(z / half_z) ** exponent) ** (-1.0 / exponent)

    inner_scale = inf
    if abs(x) > 1e-9:
        inner_scale = min(inner_scale, layout.ROOF_INNER_HALF_X / abs(x))
    if abs(z) > 1e-9:
        inner_scale = min(inner_scale, layout.ROOF_INNER_HALF_Z / abs(z))
    return outer_scale, inner_scale


def roof_contains(x, z):
    """True between the pitch opening and the glass, where the roof is solid."""
    outer_scale, inner_scale = roof_scales(x, z)
    return outer_scale >= 1.0 and inner_scale <= 1.0


def roof_height_at(x, z):
    """Height of the roof's top surface above a plan position."""
    outer_scale, inner_scale = roof_scales(x, z)
    span = outer_scale - inner_scale
    blend = 0.0 if span <= 1e-9 else (1.0 - inner_scale) / span
    blend = max(0.0, min(1.0, blend))
    return layout.ROOF_INNER_Y + (layout.ROOF_OUTER_Y - layout.ROOF_INNER_Y) * blend


# ---------------------------------------------------------------- floodlights
def build_floodlights():
    """Four masts outside the glass, each with a bank of lamps facing the pitch."""
    masts = QuadBuilder()
    lamps = QuadBuilder()

    for position, inward_direction in floodlight_towers():
        add_floodlight_tower(masts, lamps, position, inward_direction)

    return [
        Obj("floodlight masts", masts.mesh(), "steel"),
        Obj("floodlight lamps", lamps.mesh(), "lamp"),
    ]


def floodlight_towers():
    """Position and facing direction of each tower (towards the pitch)."""
    towers = []
    for x in (-layout.FLOODLIGHT_X, layout.FLOODLIGHT_X):
        for z in (-layout.FLOODLIGHT_Z, layout.FLOODLIGHT_Z):
            length = (x * x + z * z) ** 0.5
            towers.append(((x, z), (-x / length, 0.0, -z / length)))
    return tuple(towers)


def add_floodlight_tower(masts, lamps, position, inward_direction):
    x, z = position
    base = layout.STAND_BASE_Y
    height = layout.FLOODLIGHT_HEIGHT + 0.10       # foot sunk into the deck

    add_box(masts, (x, base + height * 0.5 - 0.05, z),
            (1.1, height, 1.1), (4.0, 4.0))

    along = (inward_direction[2], 0.0, -inward_direction[0])
    bank_y = height - 3.5

    add_oriented_box(masts,
                     lamp_offset(x, z, inward_direction, 0.55, bank_y),
                     along, inward_direction, (8.2, 3.4, 0.5))

    for column in range(6):
        for row in range(3):
            centre = lamp_offset(
                x, z, inward_direction, 0.95, bank_y + (row - 1.0) * 0.95,
            )
            centre = (centre[0] + along[0] * (column - 2.5) * 1.25,
                      centre[1],
                      centre[2] + along[2] * (column - 2.5) * 1.25)
            add_oriented_box(lamps, centre, along, inward_direction,
                             (1.05, 0.72, 0.28))


def lamp_offset(x, z, inward_direction, distance, y):
    return (x + inward_direction[0] * distance,
            y,
            z + inward_direction[2] * distance)


def add_oriented_box(builder, centre, right, forward, size):
    """A box aligned to a horizontal (right, up, forward) frame.

    Axis-aligned boxes cannot represent a lamp bank that faces the pitch at an
    angle, so the eight corners are placed on the frame's own axes.
    """
    half_right, half_height, half_depth = (extent * 0.5 for extent in size)

    def corner(right_step, height_step, depth_step):
        return (
            centre[0] + right[0] * right_step + forward[0] * depth_step,
            centre[1] + height_step,
            centre[2] + right[2] * right_step + forward[2] * depth_step,
        )

    points = {}
    for right_step in (-1, 1):
        for height_step in (-1, 1):
            for depth_step in (-1, 1):
                points[(right_step, height_step, depth_step)] = corner(
                    right_step * half_right,
                    height_step * half_height,
                    depth_step * half_depth,
                )

    builder.quad((points[(1, -1, -1)], points[(1, -1, 1)],
                  points[(1, 1, 1)], points[(1, 1, -1)]), right)
    builder.quad((points[(-1, -1, -1)], points[(-1, 1, -1)],
                  points[(-1, 1, 1)], points[(-1, -1, 1)]),
                 (-right[0], 0.0, -right[2]))
    builder.quad((points[(-1, 1, -1)], points[(1, 1, -1)],
                  points[(1, 1, 1)], points[(-1, 1, 1)]), (0.0, 1.0, 0.0))
    builder.quad((points[(-1, -1, -1)], points[(-1, -1, 1)],
                  points[(1, -1, 1)], points[(1, -1, -1)]), (0.0, -1.0, 0.0))
    builder.quad((points[(-1, -1, 1)], points[(1, -1, 1)],
                  points[(1, 1, 1)], points[(-1, 1, 1)]), forward)
    builder.quad((points[(-1, -1, -1)], points[(-1, 1, -1)],
                  points[(1, 1, -1)], points[(1, -1, -1)]),
                 (-forward[0], 0.0, -forward[2]))


# ---------------------------------------------------------------- goals
BOARD_SETBACK = 1.0            # hoardings stand this far inside the stand front
CREST_SIZE = 0.88              # square crest on the hoarding face
CREST_INSET = 0.015            # just in front of the hoarding face
CREST_TUNNEL_GAP = 3.0         # metres from the tunnel edge to the crest centre
TUNNEL_CREST_SIZE = 2.2        # big crest above the tunnel mouth
TUNNEL_SIGN_SIZE = 2.5         # dark board behind it
TUNNEL_SIGN_INSET = 0.02       # just in front of the row above the tunnel


class UprightQuadBuilder:
    """Like QuadBuilder, but texture v=0 sits at the top of each quad.

    Texture uploads keep the image's top row at t=0, while QuadBuilder puts
    t=0 on its first corner (bottom-left). Upright signs and crests need the
    opposite, so this small builder keeps their images the right way up.
    """

    def __init__(self):
        self.vertices = []
        self.indices = []

    def quad(self, corners, normal):
        base = len(self.vertices) // 8
        uvs = ((0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0))
        for corner, (u, v) in zip(corners, uvs):
            self.vertices.extend((
                float(corner[0]), float(corner[1]), float(corner[2]),
                float(normal[0]), float(normal[1]), float(normal[2]),
                u, v,
            ))
        self.indices.extend((base, base + 1, base + 2,
                             base, base + 2, base + 3))

    def mesh(self):
        return Mesh(self.vertices, self.indices)


def build_ground_emblems():
    """Manchester United crests on the hoardings and above the tunnel.

    Crest model: "Manchester United" by Suraj-456tyu (Sketchfab), CC-BY-4.0;
    see assets/models/manchester_united/license.txt. Baked to a texture by
    tools/prepare_crest.py.
    """
    builder = UprightQuadBuilder()

    for frame in stand_frames():
        if tunnel_active() and frame.name == layout.TUNNEL_SIDE:
            offset = layout.TUNNEL_HALF_WIDTH + CREST_TUNNEL_GAP
            centres = (-offset, offset)
        else:
            centres = (0.0,)
        for centre in centres:
            add_ground_emblem(builder, frame, centre)

    sign_board = QuadBuilder()
    add_tunnel_crest(builder, sign_board)

    return [
        Obj("Manchester United crests", builder.mesh(), "manchester_united"),
        Obj("Manchester United tunnel sign", sign_board.mesh(), "board"),
    ]


def add_ground_emblem(builder, frame, centre_u):
    """One crest on the pitch-facing side of an advertising board."""
    normal = inward(frame)
    right = (normal[2], 0.0, -normal[0])
    y = layout.Y_RUNOFF + layout.BOARD_HEIGHT * 0.5
    face = (-BOARD_SETBACK - layout.BOARD_THICKNESS * 0.5 - CREST_INSET)
    centre = frame.to_world(centre_u, face, y)
    add_crest_quad(builder, centre, right, normal, CREST_SIZE)


def add_tunnel_crest(crest_builder, board_builder):
    """Big crest on a dark board above the tunnel mouth, facing the pitch."""
    if not tunnel_active():
        return

    # The first terrace row above the tunnel starts one row past the cut.
    row = layout.TUNNEL_CLEAR_ROWS
    sign = tunnel_sign()
    along = sign * (tunnel_front() + row * layout.ROW_DEPTH
                    - TUNNEL_SIGN_INSET)
    bottom = (layout.STAND_BASE_Y + layout.FRONT_BARRIER
              + row * layout.ROW_RISE)
    centre_y = bottom + TUNNEL_SIGN_SIZE * 0.5

    normal = [0.0, 0.0, 0.0]
    normal[tunnel_axis()] = -sign
    normal = tuple(normal)
    right = (normal[2], 0.0, -normal[0])

    centre = tunnel_point(along, 0.0, centre_y)
    add_plane_quad(board_builder, centre, right, normal, TUNNEL_SIGN_SIZE)
    crest_centre = tunnel_point(along - sign * 0.02, 0.0, centre_y)
    add_crest_quad(crest_builder, crest_centre, right, normal,
                   TUNNEL_CREST_SIZE)


def quad_corners(centre, right, normal, size):
    """Bottom-left, bottom-right, top-right, top-left of an upright quad."""
    half = size * 0.5
    up = (0.0, 1.0, 0.0)

    def corner(side, lift):
        return (centre[0] + right[0] * side * half + up[0] * lift * half,
                centre[1] + right[1] * side * half + up[1] * lift * half,
                centre[2] + right[2] * side * half + up[2] * lift * half)

    return (corner(-1.0, -1.0), corner(1.0, -1.0),
            corner(1.0, 1.0), corner(-1.0, 1.0))


def add_crest_quad(builder, centre, right, normal, size):
    builder.quad(quad_corners(centre, right, normal, size), normal)


def add_plane_quad(builder, centre, right, normal, size):
    builder.quad(quad_corners(centre, right, normal, size), normal, (1.0, 1.0))


def build_goals():
    """White frames and the netting, one mesh each."""
    frames = QuadBuilder()
    nets = QuadBuilder()

    for side in (-1.0, 1.0):
        add_goal_frame(frames, side)
        add_goal_net(nets, side)

    return [
        Obj("goal frames", frames.mesh(), "goal"),
        Obj("goal nets", nets.mesh(), "net", kind="net"),
    ]


def add_goal_frame(builder, side):
    goal_z = side * layout.PITCH_HALF_LENGTH
    base = layout.Y_PITCH
    top = base + layout.GOAL_HEIGHT
    half_width = layout.GOAL_WIDTH * 0.5
    post = layout.GOAL_POST

    for x in (-half_width, half_width):
        add_box(builder, (x, base + layout.GOAL_HEIGHT * 0.5, goal_z),
                (post, layout.GOAL_HEIGHT + post, post))

    add_box(builder, (0.0, top, goal_z),
            (layout.GOAL_WIDTH + post, post, post))


def add_goal_net(builder, side):
    goal_z = side * layout.PITCH_HALF_LENGTH
    back_z = goal_z + side * layout.GOAL_DEPTH
    base = layout.Y_PITCH
    top = base + layout.GOAL_HEIGHT
    half_width = layout.GOAL_WIDTH * 0.5

    add_back_net(builder, back_z, base, top, half_width, side)
    for x in (-half_width, half_width):
        add_side_net(builder, x, goal_z, back_z, base, top)
    add_top_net(builder, top, goal_z, back_z, half_width)


def add_back_net(builder, z, base, top, half_width, side):
    """The net at the back of the goal, facing away from the pitch."""
    thickness = layout.NET_THICKNESS
    normal = (0.0, 0.0, side)
    columns = int(layout.GOAL_WIDTH / layout.NET_SPACING)

    for index in range(columns + 1):
        x = -half_width + index * layout.NET_SPACING
        add_net_quad(builder, (
            (x - thickness * 0.5, base, z),
            (x - thickness * 0.5, top, z),
            (x + thickness * 0.5, top, z),
            (x + thickness * 0.5, base, z),
        ), normal)

    rows = int(layout.GOAL_HEIGHT / layout.NET_SPACING)
    for index in range(rows + 1):
        y = base + index * layout.NET_SPACING
        add_net_quad(builder, (
            (-half_width, y - thickness * 0.5, z),
            (half_width, y - thickness * 0.5, z),
            (half_width, y + thickness * 0.5, z),
            (-half_width, y + thickness * 0.5, z),
        ), normal)


def add_side_net(builder, x, near_z, far_z, base, top):
    thickness = layout.NET_THICKNESS
    normal = (1.0 if x > 0.0 else -1.0, 0.0, 0.0)
    length = abs(far_z - near_z)
    columns = int(length / layout.NET_SPACING)

    for index in range(columns + 1):
        z = near_z + (far_z - near_z) * index / columns
        add_net_quad(builder, (
            (x, base, z - thickness * 0.5),
            (x, top, z - thickness * 0.5),
            (x, top, z + thickness * 0.5),
            (x, base, z + thickness * 0.5),
        ), normal)

    rows = int(layout.GOAL_HEIGHT / layout.NET_SPACING)
    for index in range(rows + 1):
        y = base + index * layout.NET_SPACING
        add_net_quad(builder, (
            (x, y - thickness * 0.5, near_z),
            (x, y - thickness * 0.5, far_z),
            (x, y + thickness * 0.5, far_z),
            (x, y + thickness * 0.5, near_z),
        ), normal)


def add_top_net(builder, y, near_z, far_z, half_width):
    thickness = layout.NET_THICKNESS
    columns = int(layout.GOAL_WIDTH / layout.NET_SPACING)

    for index in range(columns + 1):
        x = -half_width + index * layout.NET_SPACING
        add_net_quad(builder, (
            (x, y - thickness * 0.5, near_z),
            (x, y - thickness * 0.5, far_z),
            (x, y + thickness * 0.5, far_z),
            (x, y + thickness * 0.5, near_z),
        ), (0.0, 1.0, 0.0))

    rows = int(abs(far_z - near_z) / layout.NET_SPACING)
    for index in range(rows + 1):
        z = near_z + (far_z - near_z) * index / rows
        add_net_quad(builder, (
            (-half_width, y, z - thickness * 0.5),
            (half_width, y, z - thickness * 0.5),
            (half_width, y, z + thickness * 0.5),
            (-half_width, y, z + thickness * 0.5),
        ), (0.0, 1.0, 0.0))


NET_SEGMENT = 0.25          # metres between net vertices (so it can bend)


def add_net_quad(builder, corners, normal):
    """A net strand, split into short pieces so the ball can bend it.

    The shader can only move existing vertices; one long quad per strand would
    stay straight no matter where the ball hits.
    """
    p0, p1, p2, p3 = (np.asarray(corner, dtype=np.float64) for corner in corners)
    length = float(np.linalg.norm(p1 - p0))
    segments = max(1, int(round(length / NET_SEGMENT)))
    for index in range(segments):
        t0 = index / segments
        t1 = (index + 1) / segments
        start = p0 + (p1 - p0) * t0
        end = p0 + (p1 - p0) * t1
        opposite_end = p3 + (p2 - p3) * t1
        opposite_start = p3 + (p2 - p3) * t0
        builder.quad((tuple(start), tuple(end), tuple(opposite_end),
                      tuple(opposite_start)), normal)


# ---------------------------------------------------------------- hoardings
def build_advertising_boards():
    """Low boards around the pitch, between the runoff and the stands."""
    builder = QuadBuilder()
    tile = (2.0, 2.0)
    y = layout.Y_RUNOFF + layout.BOARD_HEIGHT * 0.5

    side_x = layout.STAND_FRONT_X - BOARD_SETBACK   # touchline boards
    end_z = layout.STAND_FRONT_Z - BOARD_SETBACK    # goal-line boards
    thickness = layout.BOARD_THICKNESS

    add_tunnel_board(builder, y, side_x, thickness, tile)
    add_box(builder, (-side_x, y, 0.0),
            (thickness, layout.BOARD_HEIGHT, 104.0), tile)
    add_box(builder, (0.0, y, end_z),
            (52.0, layout.BOARD_HEIGHT, thickness), tile)
    add_box(builder, (0.0, y, -end_z),
            (52.0, layout.BOARD_HEIGHT, thickness), tile)

    return [Obj("advertising boards", builder.mesh(), "board")]


def add_tunnel_board(builder, y, side_x, thickness, tile):
    """The hoarding the corridor crosses, split either side of the gap."""
    half = 52.0
    gap = layout.TUNNEL_HALF_WIDTH
    piece = half - gap
    if piece <= 0.0:
        return

    x = tunnel_sign() * side_x
    for side in (-1.0, 1.0):
        add_box(builder, (x, y, side * (gap + half) * 0.5),
                (thickness, layout.BOARD_HEIGHT, piece), tile)

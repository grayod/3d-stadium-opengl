"""The land, the pitch and the painted lines."""

from math import asin, pi

from gfx.mesh import (QuadBuilder, add_ground_arc, add_ground_line,
                      add_ground_ring, make_plane)
from scene import layout
from scene.objects import Obj


def build_land_apron():
    """Flat asphalt stretching inland; the fog hides where it ends."""
    width = layout.APRON_MAX_X - layout.APRON_MIN_X
    depth = layout.APRON_MAX_Z - layout.APRON_MIN_Z
    center = (layout.APRON_MIN_X + width * 0.5, layout.Y_LAND, 0.0)
    mesh = make_plane(center, (width, depth), uv_tile=layout.TILE_ASPHALT)
    return [Obj("land apron", mesh, "asphalt")]


def build_pitch_runoff():
    """Grass apron just outside the touchlines."""
    mesh = make_plane(
        center=(0.0, layout.Y_RUNOFF, 0.0),
        size=(layout.PITCH_WIDTH + 2 * layout.RUNOFF_MARGIN,
              layout.PITCH_LENGTH + 2 * layout.RUNOFF_MARGIN),
        uv_tile=layout.TILE_GRASS,
    )
    return [Obj("pitch runoff", mesh, "grass")]


def build_pitch():
    """The playing surface: one quad, UVs repeated along the length."""
    mesh = make_plane(
        center=(0.0, layout.Y_PITCH, 0.0),
        size=(layout.PITCH_WIDTH, layout.PITCH_LENGTH),
        uv_tile=layout.TILE_GRASS,
    )
    return [Obj("pitch", mesh, "grass")]


def _add_rectangle_outline(builder, x0, z0, x1, z1, width, y):
    add_ground_line(builder, x0, z0, x1, z0, width, y)
    add_ground_line(builder, x1, z0, x1, z1, width, y)
    add_ground_line(builder, x1, z1, x0, z1, width, y)
    add_ground_line(builder, x0, z1, x0, z0, width, y)


def _add_penalty_area(builder, side):
    """side = -1 for the south goal, +1 for the north one."""
    goal_z = side * layout.PITCH_HALF_LENGTH
    back_z = goal_z - side * layout.PENALTY_DEPTH
    half = layout.PENALTY_HALF_WIDTH
    width = layout.LINE_WIDTH
    y = layout.Y_MARKING
    add_ground_line(builder, -half, back_z, half, back_z, width, y)
    add_ground_line(builder, -half, goal_z, -half, back_z, width, y)
    add_ground_line(builder, half, goal_z, half, back_z, width, y)


def _add_goal_area(builder, side):
    goal_z = side * layout.PITCH_HALF_LENGTH
    back_z = goal_z - side * layout.GOAL_AREA_DEPTH
    half = layout.GOAL_AREA_HALF_WIDTH
    width = layout.LINE_WIDTH
    y = layout.Y_MARKING
    add_ground_line(builder, -half, back_z, half, back_z, width, y)
    add_ground_line(builder, -half, goal_z, -half, back_z, width, y)
    add_ground_line(builder, half, goal_z, half, back_z, width, y)


def _add_penalty_arc(builder, side):
    """The 'D': the part of the 9.15 m circle outside the penalty area."""
    spot_z = side * (layout.PITCH_HALF_LENGTH - layout.PENALTY_SPOT_DISTANCE)
    radius = layout.PENALTY_ARC_RADIUS
    # Angles are measured from +X (x = cos, z = sin). The arc crosses the
    # 16.5 m line where the spot-to-line overhang meets the radius.
    overhang = layout.PENALTY_DEPTH - layout.PENALTY_SPOT_DISTANCE
    half_angle = asin(overhang / radius)
    if side > 0.0:
        start, end = pi + half_angle, 2.0 * pi - half_angle
    else:
        start, end = half_angle, pi - half_angle
    add_ground_arc(builder, 0.0, spot_z, radius, layout.LINE_WIDTH,
                   layout.Y_MARKING, start, end)


def build_pitch_markings():
    """Every painted line, batched into one draw call."""
    builder = QuadBuilder()
    y = layout.Y_MARKING
    width = layout.LINE_WIDTH

    _add_rectangle_outline(
        builder,
        -layout.PITCH_HALF_WIDTH, -layout.PITCH_HALF_LENGTH,
        layout.PITCH_HALF_WIDTH, layout.PITCH_HALF_LENGTH,
        width, y,
    )
    add_ground_line(builder, -layout.PITCH_HALF_WIDTH, 0.0,
                    layout.PITCH_HALF_WIDTH, 0.0, width, y)
    add_ground_ring(builder, 0.0, 0.0, layout.CENTRE_CIRCLE_RADIUS, width, y)
    add_ground_ring(builder, 0.0, 0.0, 0.25, 0.5, y, segments=20)

    for side in (-1, 1):
        _add_penalty_area(builder, side)
        _add_goal_area(builder, side)
        _add_penalty_arc(builder, side)
        add_ground_ring(
            builder,
            0.0,
            side * (layout.PITCH_HALF_LENGTH - layout.PENALTY_SPOT_DISTANCE),
            0.22, 0.44, y, segments=16,
        )

    return [Obj("pitch markings", builder.mesh(), "marking")]

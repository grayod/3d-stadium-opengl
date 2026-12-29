"""The waterfront: the esplanade, the sea wall and its railing."""

from gfx.mesh import QuadBuilder, add_box, make_box, make_plane
from scene import layout
from scene.objects import Obj
from scene.railing import add_railing, spaced_points


def build_esplanade():
    """Paved strip along the shore where the bridge lands."""
    mesh = make_plane(
        center=(layout.SHORE_X + layout.ESPLANADE_DEPTH * 0.5,
                layout.Y_DECK, 0.0),
        size=(layout.ESPLANADE_DEPTH, layout.ESPLANADE_LENGTH),
        uv_tile=layout.TILE_PAVING,
    )
    return [Obj("esplanade", mesh, "paving")]


def build_seawall():
    """Vertical face between the paving and the water."""
    height = layout.Y_DECK - layout.DECK_WALL_BOTTOM
    mesh = make_box(
        center=(layout.SHORE_X - 0.6,
                layout.DECK_WALL_BOTTOM + height * 0.5, 0.0),
        size=(1.2, height, layout.WATERFRONT_LENGTH),
        uv_tile=(layout.TILE_CONCRETE, layout.TILE_CONCRETE),
    )
    return [Obj("seawall", mesh, "concrete")]


def build_waterfront_railing():
    """Railing along the water, broken where the bridge arrives."""
    x = layout.SHORE_X + 0.6
    half = layout.ESPLANADE_LENGTH * 0.5
    points = spaced_points((x, -half), (x, half), layout.RAIL_POST_SPACING)

    builder = QuadBuilder()
    add_railing(builder, points, layout.Y_DECK, skip=bridge_gap)
    return [Obj("waterfront railing", builder.mesh(), "railing")]


def bridge_gap(start, end):
    mid_z = (start[1] + end[1]) * 0.5
    return abs(mid_z) < layout.BRIDGE_HALF_WIDTH + 0.6


def build_kerb():
    """Granite edge between the raised esplanade and the asphalt behind it."""
    builder = QuadBuilder()
    height = layout.KERB_HEIGHT + 0.10          # 10 cm buried in the asphalt
    top = layout.Y_DECK + 0.02
    x = layout.SHORE_X + layout.ESPLANADE_DEPTH

    add_box(builder,
            (x, top - height * 0.5, 0.0),
            (layout.KERB_WIDTH, height, layout.ESPLANADE_LENGTH),
            (2.0, 2.0))
    return [Obj("kerb", builder.mesh(), "concrete")]

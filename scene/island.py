"""The pier the stadium stands on, and the footbridge back to land."""

from gfx.mesh import QuadBuilder, add_box, make_box, make_plane
from gfx.shapes import make_ground_polygon, perimeter_ring, ring_length
from scene import layout
from scene.objects import Obj
from scene.railing import add_railing, spaced_points


# ---------------------------------------------------------------- the pier
def build_island_deck():
    """Paved platform in the water, plus the wall that holds it up."""
    points = perimeter_ring(layout.DECK_HALF_X, layout.DECK_HALF_Z,
                            layout.DECK_ROUNDNESS, layout.DECK_SEGMENTS)
    paving = make_ground_polygon(points, layout.Y_DECK, layout.TILE_PAVING)

    builder = QuadBuilder()
    add_pier_wall(builder, points)

    return [
        Obj("island paving", paving, "paving"),
        Obj("island pier", builder.mesh(), "concrete"),
    ]


def add_pier_wall(builder, points):
    height = layout.Y_DECK - layout.DECK_WALL_BOTTOM
    tile = layout.TILE_CONCRETE
    count = len(points)

    for index in range(count):
        start = points[index]
        end = points[(index + 1) % count]
        dx, dz = end[0] - start[0], end[1] - start[1]
        length = (dx * dx + dz * dz) ** 0.5
        if length < 1e-6:
            continue
        normal = (dz / length, 0.0, -dx / length)
        builder.quad((
            (start[0], layout.Y_DECK, start[1]),
            (end[0], layout.Y_DECK, end[1]),
            (end[0], layout.DECK_WALL_BOTTOM, end[1]),
            (start[0], layout.DECK_WALL_BOTTOM, start[1]),
        ), normal, (length / tile, height / tile))


def build_deck_fence():
    """Railing around the whole pier, so nobody walks into the sea."""
    inset = layout.DECK_EDGE_INSET
    outline = perimeter_ring(layout.DECK_HALF_X - inset,
                             layout.DECK_HALF_Z - inset,
                             layout.DECK_ROUNDNESS, layout.DECK_SEGMENTS)
    count = max(8, round(ring_length(outline) / layout.RAIL_POST_SPACING))
    points = perimeter_ring(layout.DECK_HALF_X - inset,
                            layout.DECK_HALF_Z - inset,
                            layout.DECK_ROUNDNESS, count)

    builder = QuadBuilder()
    add_railing(builder, points, layout.Y_DECK, closed=True,
                skip=bridge_opening)
    return [Obj("deck railing", builder.mesh(), "railing")]


def bridge_opening(start, end):
    """Leave the bridge mouth free of railing."""
    mid_x = (start[0] + end[0]) * 0.5
    mid_z = (start[1] + end[1]) * 0.5
    return (mid_x > layout.DECK_HALF_X - 3.0
            and abs(mid_z) < layout.BRIDGE_HALF_WIDTH + 0.6)


# ---------------------------------------------------------------- bridge
def build_bridge_deck():
    """Deck slab spanning the water, with paving on top."""
    start_x = layout.DECK_HALF_X - 1.0
    end_x = layout.SHORE_X + 0.5
    length = end_x - start_x
    width = 2.0 * layout.BRIDGE_HALF_WIDTH
    center_x = (start_x + end_x) * 0.5

    deck = make_box(
        center=(center_x, layout.Y_DECK - layout.BRIDGE_THICKNESS * 0.5, 0.0),
        size=(length, layout.BRIDGE_THICKNESS, width),
        uv_tile=(layout.TILE_CONCRETE, layout.TILE_CONCRETE),
    )
    paving = make_plane(
        center=(center_x, layout.Y_DECK + 0.015, 0.0),
        size=(length, width),
        uv_tile=layout.TILE_PAVING,
    )

    return [
        Obj("bridge deck", deck, "concrete"),
        Obj("bridge paving", paving, "paving"),
    ]


def build_bridge_piers():
    """Two legs and a cross-beam under each of the bridge's piers."""
    builder = QuadBuilder()
    spacing = layout.BRIDGE_LENGTH / (layout.BRIDGE_PIER_COUNT + 1)
    leg_height = layout.BRIDGE_PIER_TOP - layout.DECK_WALL_BOTTOM
    leg_y = layout.DECK_WALL_BOTTOM + leg_height * 0.5
    beam_y = layout.BRIDGE_PIER_TOP - 0.4
    tile = (layout.TILE_CONCRETE, layout.TILE_CONCRETE)

    for index in range(1, layout.BRIDGE_PIER_COUNT + 1):
        x = layout.DECK_HALF_X + spacing * index
        for z in (-9.0, 9.0):
            add_box(builder, (x, leg_y, z), (1.6, leg_height, 1.6), tile)
        add_box(builder, (x, beam_y, 0.0),
                (1.2, 0.8, 2.0 * layout.BRIDGE_HALF_WIDTH - 2.0), tile)

    return [Obj("bridge piers", builder.mesh(), "concrete")]


def build_bridge_railings():
    """Railings down both sides of the bridge."""
    builder = QuadBuilder()
    z = layout.BRIDGE_HALF_WIDTH - 0.15

    for side in (-1.0, 1.0):
        points = spaced_points((layout.DECK_HALF_X + 1.0, side * z),
                               (layout.SHORE_X - 0.5, side * z),
                               layout.RAIL_POST_SPACING)
        add_railing(builder, points, layout.Y_DECK + 0.015)

    return [Obj("bridge railing", builder.mesh(), "railing")]

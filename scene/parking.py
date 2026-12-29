"""A professional paved parking lot on the inland apron.

Two straight rows share a central aisle. The painted grid, outer kerb and
wheel stops are one batched mesh; the streetlights reuse the connector-road
lamp column/head built in `scene.furniture`, with a `base_y` for land height.
"""

from gfx.mesh import QuadBuilder, add_box, add_ground_line, make_plane
from scene import layout
from scene.furniture import add_lamp_column, add_lamp_head
from scene.objects import Obj


def build_parking_spaces():
    """Paved lot + painted bays + kerb + wheel stops; one mesh per material."""
    lot = make_plane(
        center=((layout.PARKING_X0 + layout.PARKING_X1) * 0.5,
                layout.Y_LAND + layout.PARKING_RAISE, 0.0),
        size=(layout.PARKING_WIDTH, layout.PARKING_DEPTH),
        uv_tile=layout.TILE_ASPHALT,
    )

    markings = QuadBuilder()
    add_parking_markings(markings)

    kerb = QuadBuilder()
    add_parking_kerb(kerb)

    stops = QuadBuilder()
    add_wheel_stops(stops)

    return [
        Obj("parking lot", lot, "asphalt"),
        Obj("parking markings", markings.mesh(), "marking"),
        Obj("parking kerb", kerb.mesh(), "concrete"),
        Obj("parking bumper stops", stops.mesh(), "concrete"),
    ]


def add_parking_markings(builder):
    """White bay lines, border and a central aisle centre line."""
    y = layout.Y_LAND + layout.PARKING_RAISE + 0.005
    width = layout.PARKING_LINE_WIDTH
    x0, x1 = layout.PARKING_X0, layout.PARKING_X1
    z0, z1 = layout.PARKING_Z0, layout.PARKING_Z1
    border = layout.PARKING_BORDER

    # outer border
    add_ground_line(builder, x0 + border, z0 + border, x1 - border, z0 + border,
                    width, y)
    add_ground_line(builder, x1 - border, z0 + border, x1 - border, z1 - border,
                    width, y)
    add_ground_line(builder, x1 - border, z1 - border, x0 + border, z1 - border,
                    width, y)
    add_ground_line(builder, x0 + border, z1 - border, x0 + border, z0 + border,
                    width, y)

    # row split: the two parking rows either side of the central aisle
    row_x = layout.PARKING_X0 + border + layout.PARKING_SPACE_WIDTH
    add_ground_line(builder, row_x, z0 + border, row_x, z1 - border, width, y)
    aisle_x = row_x + layout.PARKING_AISLE_WIDTH
    add_ground_line(builder, aisle_x, z0 + border, aisle_x, z1 - border, width, y)
    row_x2 = aisle_x + layout.PARKING_SPACE_WIDTH
    add_ground_line(builder, row_x2, z0 + border, row_x2, z1 - border, width, y)

    # central aisle centre line
    centre_x = row_x + layout.PARKING_AISLE_WIDTH * 0.5
    add_ground_line(builder, centre_x, z0 + border, centre_x, z1 - border,
                    width * 0.5, y)

    # bay separators at each end of every straight bay
    space = layout.PARKING_SPACE_LENGTH
    first_z = z0 + border
    for side in (1, 2):
        left_x, right_x = parking_row_x(side)
        for bay in range(layout.PARKING_BAYS + 1):
            z = first_z + bay * space
            add_ground_line(builder, left_x, z, right_x, z, width, y)

    # end-of-bay lines for the aisle
    add_ground_line(builder, row_x, first_z, aisle_x, first_z, width, y)
    add_ground_line(builder, row_x, first_z + layout.PARKING_BAYS * space,
                    aisle_x, first_z + layout.PARKING_BAYS * space, width, y)


def parking_row_x(side):
    """x bounds of one parking row; side=1 west row, side=2 east row."""
    border = layout.PARKING_BORDER
    west0 = layout.PARKING_X0 + border
    west1 = west0 + layout.PARKING_SPACE_WIDTH
    east0 = west1 + layout.PARKING_AISLE_WIDTH
    east1 = east0 + layout.PARKING_SPACE_WIDTH
    if side == 1:
        return west0, west1
    return east0, east1


def parking_spots():
    """Car-space centres: (x, z, yaw), two rows around the central aisle."""
    spots = []
    first_z = layout.PARKING_Z0 + layout.PARKING_BORDER
    space = layout.PARKING_SPACE_LENGTH
    for side in (1, 2):
        left_x, right_x = parking_row_x(side)
        x = (left_x + right_x) * 0.5
        yaw = 0.0 if side == 1 else 180.0
        for bay in range(layout.PARKING_BAYS):
            z = first_z + bay * space + space * 0.5
            spots.append((x, z, yaw))
    return spots


def add_parking_kerb(builder):
    """Low concrete kerb around the lot edge."""
    height = layout.PARKING_KERB_HEIGHT
    width = layout.PARKING_KERB_WIDTH
    y = layout.Y_LAND + layout.PARKING_RAISE
    x0, x1 = layout.PARKING_X0, layout.PARKING_X1
    z0, z1 = layout.PARKING_Z0, layout.PARKING_Z1

    add_box(builder, ((x0 + x1) * 0.5, y + height * 0.5, z0 - width * 0.5),
            (x1 - x0 + width, height, width), (2.0, 2.0))
    add_box(builder, ((x0 + x1) * 0.5, y + height * 0.5, z1 + width * 0.5),
            (x1 - x0 + width, height, width), (2.0, 2.0))
    add_box(builder, (x0 - width * 0.5, y + height * 0.5, (z0 + z1) * 0.5),
            (width, height, z1 - z0 + width), (2.0, 2.0))
    add_box(builder, (x1 + width * 0.5, y + height * 0.5, (z0 + z1) * 0.5),
            (width, height, z1 - z0 + width), (2.0, 2.0))


def add_wheel_stops(builder):
    """Small concrete stops at the pitch end of each straight bay."""
    y = layout.Y_LAND + layout.PARKING_RAISE + layout.PARKING_BUMPER_HEIGHT * 0.5
    space = layout.PARKING_SPACE_LENGTH
    first_z = layout.PARKING_Z0 + layout.PARKING_BORDER

    for side in (1, 2):
        left_x, right_x = parking_row_x(side)
        x = (left_x + right_x) * 0.5
        for bay in range(layout.PARKING_BAYS):
            # Front edge of the bay, on the central-aisle side.
            if side == 1:
                z = first_z + bay * space + space
            else:
                z = first_z + bay * space
            add_box(builder, (x, y, z),
                    (layout.PARKING_SPACE_WIDTH - 0.2,
                     layout.PARKING_BUMPER_HEIGHT,
                     layout.PARKING_BUMPER_DEPTH), (1.0, 1.0))


def build_parking_streetlights():
    """Connector-road streetlights, moved to the parking-lot edges."""
    columns = QuadBuilder()
    heads = QuadBuilder()
    base_y = layout.Y_LAND + layout.PARKING_RAISE

    for x, z in parking_lamp_positions():
        add_lamp_column(columns, x, z, base_y=base_y)
        add_lamp_head(heads, x, z, base_y=base_y)

    return [
        Obj("parking lamp columns", columns.mesh(), "steel"),
        Obj("parking lamp heads", heads.mesh(), "street_lamp"),
    ]


def parking_lamp_positions():
    """Two edge lights per lot end plus spaced lights along the outer edges."""
    spacing = layout.PARKING_LAMP_SPACING
    x0, x1 = layout.PARKING_X0, layout.PARKING_X1
    z0, z1 = layout.PARKING_Z0, layout.PARKING_Z1
    margin = layout.PARKING_BORDER + 0.4
    positions = []

    # along the outer east/west edges
    z = z0 + margin
    while z <= z1 - margin + 1e-9:
        positions.append((x0 + margin, z))
        positions.append((x1 - margin, z))
        z += spacing

    # ends, just inside the kerb
    positions.append(((x0 + x1) * 0.5, z0 + margin))
    positions.append(((x0 + x1) * 0.5, z1 - margin))
    return positions

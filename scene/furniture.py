"""Street furniture: lamp columns on the bridge and the flags at the landing.

One function builds each material, so all the poles and all the glowing heads
are two draw calls even though there are dozens of each.
"""

from gfx.mesh import QuadBuilder, add_box
from gfx.shapes import perimeter_ring
from scene import layout
from scene.objects import Obj

BANNER_WIDTH = 1.30
BANNER_HEIGHT = 3.00
BANNER_THICKNESS = 0.08
BANNER_DROP = 0.75
SINK = 0.10                 # poles start below the paving, never coplanar


def build_lamp_columns():
    """Slender steel poles along the bridge and the esplanade."""
    builder = QuadBuilder()
    for x, z in lamp_positions():
        add_lamp_column(builder, x, z)
    return [Obj("lamp columns", builder.mesh(), "steel")]


def build_lamp_heads():
    """The lamp boxes themselves; they glow once the floodlights come on."""
    builder = QuadBuilder()
    for x, z in lamp_positions():
        add_lamp_head(builder, x, z)
    return [Obj("lamp heads", builder.mesh(), "street_lamp")]


def lamp_positions():
    positions = []
    z_walk = layout.BRIDGE_HALF_WIDTH - 1.4

    x = layout.DECK_HALF_X + 4.0
    while x < layout.SHORE_X - 2.0:
        positions += [(x, z_walk), (x, -z_walk)]
        x += layout.LAMP_SPACING

    x_shore = layout.SHORE_X + layout.ESPLANADE_DEPTH - 3.0
    z = -layout.ESPLANADE_LENGTH * 0.5 + 10.0
    while z <= layout.ESPLANADE_LENGTH * 0.5 - 10.0:
        if abs(z) > layout.BRIDGE_HALF_WIDTH + 8.0:
            positions.append((x_shore, z))
        z += 14.0

    positions += island_lamp_positions()
    return positions


def island_lamp_positions():
    """A ring of lamps along the pier walkway, evenly spaced by arc length."""
    ring = perimeter_ring(layout.DECK_HALF_X - 3.0, layout.DECK_HALF_Z - 3.0,
                          layout.DECK_ROUNDNESS, segments=26)
    # Leave the bridge landing clear: no pole in the middle of the entrance path.
    return [(float(x), float(z)) for x, z in ring
            if not (x > layout.DECK_HALF_X - 8.0
                    and abs(z) < layout.BRIDGE_HALF_WIDTH + 4.0)]


def add_lamp_column(builder, x, z, base_y=None):
    base_y = layout.Y_DECK if base_y is None else base_y
    base = base_y - SINK
    height = layout.LAMP_HEIGHT + SINK
    add_box(builder, (x, base + height * 0.5, z),
            (0.14, height, 0.14), (2.0, 2.0))


def add_lamp_head(builder, x, z, base_y=None):
    base_y = layout.Y_DECK if base_y is None else base_y
    add_box(builder, (x, base_y + layout.LAMP_HEIGHT, z),
            (0.36, 0.22, 0.36), (1.0, 1.0))


def build_flagpoles():
    """Flagpoles and their banners, flanking the bridge landing."""
    poles = QuadBuilder()
    banners = QuadBuilder()

    for x, z in flag_positions():
        add_flagpole(poles, banners, x, z)

    return [
        Obj("flagpoles", poles.mesh(), "steel"),
        Obj("flags", banners.mesh(), "banner"),
    ]


def flag_positions():
    x = layout.SHORE_X + 5.0
    offsets = (layout.BRIDGE_HALF_WIDTH + 4.0,
               layout.BRIDGE_HALF_WIDTH + 9.0,
               layout.BRIDGE_HALF_WIDTH + 14.0)
    return [(x, z) for z in offsets] + [(x, -z) for z in offsets]


def add_flagpole(poles, banners, x, z):
    base = layout.Y_DECK - SINK
    height = layout.FLAGPOLE_HEIGHT + SINK
    add_box(poles, (x, base + height * 0.5, z),
            (0.14, height, 0.14), (2.0, 2.0))

    centre_y = base + height - BANNER_HEIGHT * 0.5 - 0.5
    add_box(banners,
            (x - BANNER_DROP, centre_y, z),
            (BANNER_WIDTH, BANNER_HEIGHT, BANNER_THICKNESS),
            (1.0, 1.0))

"""The side tunnel: one cut through a horizontal stand, not a goalpost side.

The stadium is otherwise sealed. `in_tunnel` says whether a point lies in the
cut region; mesh builders skip quads inside it and collision ignores it.

The corridor runs along one horizontal axis: X for the east/west stands, Z for
the north/south ones. `tunnel_axis()` names that axis so no builder has to
hardcode "south" anywhere.
"""

from gfx.mesh import QuadBuilder, make_plane
from scene import layout
from scene.objects import Obj

# side name -> (axis index, sign). Axis 0 is X, axis 2 is Z.
TUNNEL_SIDES = {
    "east": (0, 1.0),
    "west": (0, -1.0),
    "north": (2, 1.0),
    "south": (2, -1.0),
}


def tunnel_active():
    return layout.TUNNEL_SIDE in TUNNEL_SIDES


def tunnel_axis():
    """0 when the corridor runs along X, 2 when it runs along Z."""
    axis, _ = TUNNEL_SIDES[layout.TUNNEL_SIDE]
    return axis


def tunnel_across():
    """The horizontal axis spanned by the corridor's width."""
    return 2 - tunnel_axis()


def tunnel_sign():
    """+1 when the corridor is on the positive side of its axis."""
    _, sign = TUNNEL_SIDES[layout.TUNNEL_SIDE]
    return sign


def tunnel_front():
    """Distance from the pitch centre to the front of the breached stand."""
    return layout.STAND_FRONT_X if tunnel_axis() == 0 else layout.STAND_FRONT_Z


def tunnel_back():
    """Distance from the pitch centre to the back of the breached stand."""
    return layout.STAND_BACK_X if tunnel_axis() == 0 else layout.STAND_BACK_Z


def tunnel_point(along, across, y):
    """World point from a corridor-local offset, so one builder serves all sides."""
    point = [0.0, y, 0.0]
    point[tunnel_axis()] = along
    point[tunnel_across()] = layout.TUNNEL_CENTER + across
    return tuple(point)


def in_tunnel(point, margin=0.0):
    """True if a world point is inside the tunnel cut."""
    if not tunnel_active():
        return False

    if tunnel_sign() * point[tunnel_axis()] < -margin:
        return False
    if abs(point[tunnel_across()] - layout.TUNNEL_CENTER) > \
            layout.TUNNEL_HALF_WIDTH + margin:
        return False

    top = layout.TUNNEL_FLOOR_Y + layout.TUNNEL_HEIGHT
    if point[1] < layout.TUNNEL_FLOOR_Y - margin or point[1] > top + margin:
        return False

    return True


def in_tunnel_xz(point, margin=0.0):
    """True if (x, z) is in the cut slot, ignoring height."""
    return in_tunnel((point[0], layout.TUNNEL_FLOOR_Y, point[2]), margin)


def in_tunnel_quad(corners, margin=0.0):
    """True if a quad's centre lies in the cut region."""
    count = len(corners)
    cx = sum(corner[0] for corner in corners) / count
    cy = sum(corner[1] for corner in corners) / count
    cz = sum(corner[2] for corner in corners) / count
    return in_tunnel((cx, cy, cz), margin)


def tunnel_span():
    """(inner, outer) distances of the cut through the stand, signed."""
    inner = tunnel_sign() * tunnel_front()
    outer = tunnel_sign() * tunnel_back()
    return min(inner, outer), max(inner, outer)


def build_tunnel_floor():
    """A paving strip under the cut, so the tunnel has a floor."""
    if not tunnel_active():
        return []

    inner, outer = tunnel_span()
    middle = (inner + outer) * 0.5
    length = outer - inner
    width = 2.0 * layout.TUNNEL_HALF_WIDTH

    size = (width, length) if tunnel_across() == 0 else (length, width)
    centre = (middle, layout.TUNNEL_FLOOR_Y, 0.0)
    if tunnel_axis() == 2:
        centre = (0.0, layout.TUNNEL_FLOOR_Y, middle)

    mesh = make_plane(centre, size, uv_tile=layout.TILE_PAVING)
    return [Obj("tunnel floor", mesh, "paving")]


def build_tunnel_lining():
    """Steel tunnel lining: side walls and a soffit around the cut.

    The cut leaves the terrace and the stand's back wall open over the slot;
    this lines the hole so nothing is left floating over a gap.
    """
    if not tunnel_active():
        return []

    sign = tunnel_sign()
    start = sign * tunnel_front()
    end = sign * (tunnel_back() + 0.10)      # flush with the back of the stand
    floor_y = layout.TUNNEL_FLOOR_Y
    top_y = layout.TUNNEL_FLOOR_Y + layout.TUNNEL_HEIGHT
    half = layout.TUNNEL_HALF_WIDTH

    builder = QuadBuilder()
    add_tunnel_wall(builder, start, end, -half, floor_y, top_y)
    add_tunnel_wall(builder, start, end, half, floor_y, top_y)
    add_tunnel_soffit(builder, start, end, -half, half, top_y)
    return [Obj("tunnel lining", builder.mesh(), "mullion")]


def add_tunnel_wall(builder, start, end, across, floor_y, top_y):
    """One side wall, facing into the corridor."""
    normal = [0.0, 0.0, 0.0]
    normal[tunnel_across()] = -1.0 if across > 0.0 else 1.0
    length = abs(end - start)
    builder.quad((
        tunnel_point(start, across, floor_y),
        tunnel_point(end, across, floor_y),
        tunnel_point(end, across, top_y),
        tunnel_point(start, across, top_y),
    ), tuple(normal), (length / 2.0, layout.TUNNEL_HEIGHT / 2.0))


def add_tunnel_soffit(builder, start, end, left, right, top_y):
    """The ceiling over the corridor."""
    length = abs(end - start)
    width = right - left
    builder.quad((
        tunnel_point(start, left, top_y),
        tunnel_point(start, right, top_y),
        tunnel_point(end, right, top_y),
        tunnel_point(end, left, top_y),
    ), (0.0, -1.0, 0.0), (width / 2.0, length / 2.0))

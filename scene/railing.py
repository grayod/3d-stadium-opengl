"""Steel railings: posts, horizontal bands and a handrail.

One function walks a polyline of (x, z) points and appends the railing to a
builder, so the deck edge, the bridge and the waterfront all share the same
detail. Points are expected at roughly RAIL_POST_SPACING, because a post is
placed on every one of them.
"""

import math

from gfx.mesh import add_box
from scene import layout

# (bottom, top) of each horizontal band, measured from the paving.
RAIL_BANDS = ((0.02, 0.16), (0.34, 0.40), (0.66, 0.72), (0.96, 1.02))
HANDRAIL_TOP = layout.RAIL_HEIGHT
HANDRAIL_BOTTOM = layout.RAIL_HEIGHT - 0.08


def add_railing(builder, points, base_y, closed=False, skip=None):
    """Append one railing. `skip(a, b)` omits a span, e.g. a bridge opening."""
    count = len(points)
    segment_count = count if closed else count - 1
    skipped = [False] * segment_count

    for index in range(segment_count):
        start = points[index]
        end = points[(index + 1) % count]
        if skip is not None and skip(start, end):
            skipped[index] = True
            continue
        add_rail_segment(builder, start, end, base_y)

    for index in range(count):
        if closed:
            before = skipped[(index - 1) % segment_count]
            after = skipped[index % segment_count]
        else:
            before = skipped[index - 1] if index > 0 else True
            after = skipped[index] if index < segment_count else True
        if before and after:
            continue
        add_rail_post(builder, points[index], base_y)


def add_rail_segment(builder, start, end, base_y):
    dx, dz = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dz)
    if length < 1e-6:
        return

    nx, nz = dz / length, -dx / length

    for bottom, top in RAIL_BANDS:
        corners = (
            (start[0], base_y + bottom, start[1]),
            (end[0], base_y + bottom, end[1]),
            (end[0], base_y + top, end[1]),
            (start[0], base_y + top, start[1]),
        )
        builder.quad(corners, (nx, 0.0, nz))
        back = tuple((x - nx * 0.02, y, z - nz * 0.02)
                     for x, y, z in corners)
        builder.quad(tuple(reversed(back)), (-nx, 0.0, -nz))

    add_handrail(builder, start, end, base_y, nx, nz)


def add_handrail(builder, start, end, base_y, nx, nz):
    half = layout.RAIL_HANDRAIL * 0.5
    low = base_y + HANDRAIL_BOTTOM
    high = base_y + HANDRAIL_TOP

    top = (
        (start[0] - nx * half, high, start[1] - nz * half),
        (end[0] - nx * half, high, end[1] - nz * half),
        (end[0] + nx * half, high, end[1] + nz * half),
        (start[0] + nx * half, high, start[1] + nz * half),
    )
    builder.quad(top, (0.0, 1.0, 0.0))
    underside = tuple((x, y - 0.02, z) for x, y, z in top)
    builder.quad(tuple(reversed(underside)), (0.0, -1.0, 0.0))

    side = (
        (start[0] - nx * half, low, start[1] - nz * half),
        (end[0] - nx * half, low, end[1] - nz * half),
        (end[0] - nx * half, high, end[1] - nz * half),
        (start[0] - nx * half, high, start[1] - nz * half),
    )
    builder.quad(side, (-nx, 0.0, -nz))
    inner = tuple((x + nx * 0.02, y, z + nz * 0.02) for x, y, z in side)
    builder.quad(tuple(reversed(inner)), (nx, 0.0, nz))


def add_rail_post(builder, point, base_y):
    height = layout.RAIL_HEIGHT + 0.02
    add_box(builder,
            (point[0], base_y + height * 0.5, point[1]),
            (layout.RAIL_POST, height, layout.RAIL_POST),
            (1.0, 1.0))


def spaced_points(start, end, spacing):
    """Points along a straight line, ends included."""
    dx, dz = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dz)
    count = max(1, round(length / spacing))
    return [(start[0] + dx * index / count,
             start[1] + dz * index / count) for index in range(count + 1)]

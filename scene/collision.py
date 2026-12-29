"""Collision for the free-fly camera.

The scene is procedural, so collision is generated from the same layout numbers
instead of testing the 700k-triangle meshes. The camera is a vertical capsule:
feet 1.35 m below the eye, head at the eye, radius 0.35 m. Each collider pushes
the capsule out along the shortest direction; a few passes settle corners.
"""

from dataclasses import dataclass
from math import atan2, ceil, cos, floor, hypot, inf, sin

from gfx.shapes import perimeter_ring, ring_length
from scene import layout
from scene.bathymetry import (sea_floor_y, superellipse_factor,
                              world_bottom_y)
from scene.furniture import flag_positions, lamp_positions
from scene.vegetation import sakura_positions
from scene.island import bridge_opening
from scene.shell import (gate_indices, gate_range, gate_top, shell_profile,
                         shell_ring, shell_ring_at)
from scene.stadium import (BOWL_CORNER_RADIUS, floodlight_towers, lamp_offset,
                           roof_column_points, roof_contains, roof_height_at,
                           stand_frames)
from scene.tunnel import (in_tunnel, in_tunnel_xz, tunnel_active, tunnel_axis,
                          tunnel_sign, tunnel_span)

BODY_RADIUS = 0.35
EYE_HEIGHT = 1.70
FEET_OFFSET = EYE_HEIGHT - BODY_RADIUS
MAX_STEP = 0.30
RESOLVE_PASSES = 4

# Collision broadphase: a uniform grid over XZ. A collider is filed in every
# cell its bounds (plus the capsule radius) touch, so a query only has to look
# at one cell. Very large colliders (the shell, roof, sea floor) would fill
# thousands of cells, so they stay in a small "large" list tested every time.
GRID_CELL = 8.0
GRID_MARGIN = BODY_RADIUS + 0.05
GRID_MAX_CELLS = 256


def _unit_2d(x, z):
    length = hypot(x, z)
    if length < 1e-9:
        return 1.0, 0.0
    return x / length, z / length


def _vertical_distance(feet_y, head_y, bottom, top):
    """Signed gap from the capsule to a horizontal slab."""
    if feet_y > top:
        return feet_y - top
    if head_y < bottom:
        return head_y - bottom
    return 0.0


def _inside(bounds, eye, feet):
    min_x, min_y, min_z, max_x, max_y, max_z = bounds
    return (eye[0] + BODY_RADIUS >= min_x
            and eye[0] - BODY_RADIUS <= max_x
            and eye[2] + BODY_RADIUS >= min_z
            and eye[2] - BODY_RADIUS <= max_z
            and eye[1] + BODY_RADIUS >= min_y
            and feet[1] - BODY_RADIUS <= max_y)


# ---------------------------------------------------------------- primitives
@dataclass(frozen=True)
class Box:
    """An axis-aligned box, optionally turned about Y by `yaw`."""
    center: tuple
    half: tuple
    yaw: float = 0.0

    def bounds(self):
        cx, cy, cz = self.center
        hx, hy, hz = self.half
        cosine, sine = abs(cos(self.yaw)), abs(sin(self.yaw))
        ex = hx * cosine + hz * sine
        ez = hx * sine + hz * cosine
        return (cx - ex, cy - hy, cz - ez, cx + ex, cy + hy, cz + ez)

    def push_out(self, feet, head, radius):
        cx, cy, cz = self.center
        hx, hy, hz = self.half
        cosine, sine = cos(self.yaw), sin(self.yaw)

        dx, dz = feet[0] - cx, feet[2] - cz
        lx = dx * cosine + dz * sine
        lz = -dx * sine + dz * cosine
        y0, y1 = feet[1] - cy, head[1] - cy

        qx = abs(lx) - hx
        qz = abs(lz) - hz
        h_dist = hypot(max(qx, 0.0), max(qz, 0.0))
        v_dist = _vertical_distance(y0, y1, -hy, hy)

        if h_dist > 1e-9 or abs(v_dist) > 1e-9:
            dist = hypot(h_dist, v_dist)
            if dist >= radius or dist <= 1e-9:
                return None
            nx = nz = 0.0
            if h_dist > 1e-9:
                if qx > 0.0:
                    nx = (1.0 if lx > 0.0 else -1.0) * qx / h_dist
                if qz > 0.0:
                    nz = (1.0 if lz > 0.0 else -1.0) * qz / h_dist
            ny = v_dist / dist
            push = radius - dist
            return ((nx * cosine - nz * sine) * push, ny * push,
                    (nx * sine + nz * cosine) * push)

        # The capsule axis runs through the box: leave by the nearest face.
        candidates = [
            (hx - lx + radius, (1.0, 0.0, 0.0)),
            (hx + lx + radius, (-1.0, 0.0, 0.0)),
            (hz - lz + radius, (0.0, 0.0, 1.0)),
            (hz + lz + radius, (0.0, 0.0, -1.0)),
            (hy - y0 + radius, (0.0, 1.0, 0.0)),
            (hy + y1 + radius, (0.0, -1.0, 0.0)),
        ]
        distance, normal = min((item for item in candidates if item[0] > 0.0),
                               key=lambda item: item[0])
        nx, ny, nz = normal
        return ((nx * cosine - nz * sine) * distance, ny * distance,
                (nx * sine + nz * cosine) * distance)


@dataclass(frozen=True)
class Cylinder:
    x: float
    z: float
    radius: float
    bottom: float
    top: float

    def bounds(self):
        return (self.x - self.radius, self.bottom, self.z - self.radius,
                self.x + self.radius, self.top, self.z + self.radius)

    def push_out(self, feet, head, radius):
        dx, dz = feet[0] - self.x, feet[2] - self.z
        radial = hypot(dx, dz)
        h_dist = max(radial - self.radius, 0.0)
        v_dist = _vertical_distance(feet[1], head[1], self.bottom, self.top)

        if h_dist > 1e-9 or abs(v_dist) > 1e-9:
            dist = hypot(h_dist, v_dist)
            if dist >= radius or dist <= 1e-9:
                return None
            nx, nz = _unit_2d(dx, dz) if radial > 1e-9 else (1.0, 0.0)
            ny = v_dist / dist
            push = radius - dist
            return (nx * push, ny * push, nz * push)

        candidates = [
            (self.radius - radial + radius, 0),
            (self.top - feet[1] + radius, 1),
            (head[1] - self.bottom + radius, 2),
        ]
        distance, kind = min(
            ((item[0], item[1]) for item in candidates if item[0] > 0.0),
            key=lambda item: item[0],
        )
        if kind == 0:
            nx, nz = _unit_2d(dx, dz) if radial > 1e-9 else (1.0, 0.0)
            return (nx * distance, 0.0, nz * distance)
        if kind == 1:
            return (0.0, distance, 0.0)
        return (0.0, -distance, 0.0)


@dataclass(frozen=True)
class Prism:
    """A vertical superellipse prism, centred on the origin."""
    half_x: float
    half_z: float
    exponent: float
    bottom: float
    top: float

    def bounds(self):
        return (-self.half_x, self.bottom, -self.half_z,
                self.half_x, self.top, self.half_z)

    def push_out(self, feet, head, radius):
        x, z = feet[0], feet[2]
        radial = hypot(x, z)
        f = ((abs(x / self.half_x) ** self.exponent
              + abs(z / self.half_z) ** self.exponent)
             ** (1.0 / self.exponent)) if radial > 1e-9 else 0.0

        inside_footprint = f < 1.0
        h_dist = 0.0 if inside_footprint or f <= 1e-9 \
            else radial * (1.0 - 1.0 / f)
        v_dist = _vertical_distance(feet[1], head[1], self.bottom, self.top)

        if h_dist > 1e-9 or abs(v_dist) > 1e-9:
            dist = hypot(h_dist, v_dist)
            if dist >= radius or dist <= 1e-9:
                return None
            nx, nz = _unit_2d(x, z) if radial > 1e-9 else (1.0, 0.0)
            ny = v_dist / dist
            push = radius - dist
            return (nx * push, ny * push, nz * push)

        # Inside the solid: leave by the nearest side, top or bottom.
        side = radial * (1.0 / f - 1.0) + radius if f > 1e-9 \
            else min(self.half_x, self.half_z) + radius
        candidates = [
            (side, (1, 0)),
            (self.top - feet[1] + radius, (0, 1)),
            (head[1] - self.bottom + radius, (0, -1)),
        ]
        distance, (kind, sign) = min(
            (item for item in candidates if item[0] > 0.0),
            key=lambda item: item[0],
        )
        if kind == 1:
            nx, nz = _unit_2d(x, z) if radial > 1e-9 else (1.0, 0.0)
            return (nx * distance, 0.0, nz * distance)
        return (0.0, sign * distance, 0.0)


@dataclass(frozen=True)
class Shell:
    """The tapered, twisted glass wall; solid only as a thin vertical surface."""
    base_half_x: float
    base_half_z: float
    top_half_x: float
    top_half_z: float
    bottom: float
    height: float
    exponent: float
    twist_degrees: float
    gate_top: float
    gate_half_width: float

    def bounds(self):
        return (-self.base_half_x, self.bottom, -self.base_half_z,
                self.base_half_x, self.bottom + self.height, self.base_half_z)

    def push_out(self, feet, head, radius):
        best = None
        for y in (feet[1], (feet[1] + head[1]) * 0.5, head[1]):
            if y < self.bottom or y > self.bottom + self.height:
                continue
            push = self._push_at(feet[0], y, feet[2], radius)
            if push is not None and (best is None or push[3] > best[3]):
                best = push
        return None if best is None else best[:3]

    def _push_at(self, x, y, z, radius):
        if in_tunnel((x, y, z)):
            return None
        t = (y - self.bottom) / self.height
        half_x = self.base_half_x + (self.top_half_x - self.base_half_x) * t
        half_z = self.base_half_z + (self.top_half_z - self.base_half_z) * t
        twist = self.twist_degrees * t

        angle = twist * 3.141592653589793 / 180.0
        cosine, sine = cos(angle), sin(angle)
        lx = x * cosine + z * sine
        lz = -x * sine + z * cosine

        radial = hypot(lx, lz)
        if radial < 1e-9:
            return None
        f = ((abs(lx / half_x) ** self.exponent
              + abs(lz / half_z) ** self.exponent)
             ** (1.0 / self.exponent))

        if y <= self.gate_top and x > half_x * 0.5:
            gate_z = x * (sine / cosine) if abs(cosine) > 1e-9 else 0.0
            if abs(z - gate_z) < self.gate_half_width:
                return None

        if f < 1.0:
            distance = radial * (1.0 / f - 1.0)
            penetration = radius - distance
            if penetration <= 0.0:
                return None
            nx, nz = _unit_2d(lx, lz)
            return (-nx * penetration, 0.0, -nz * penetration, penetration)

        distance = radial * (1.0 - 1.0 / f)
        penetration = radius - distance
        if penetration <= 0.0:
            return None
        nx, nz = _unit_2d(lx, lz)
        return (nx * penetration, 0.0, nz * penetration, penetration)


@dataclass(frozen=True)
class SeaFloor:
    """Generated sea floor; water volume itself is not solid."""

    def bounds(self):
        return (-6000.0, world_bottom_y(), -12000.0,
                layout.SHORE_X, layout.SEA_LEVEL, 12000.0)

    def push_out(self, feet, head, radius):
        x, z = feet[0], feet[2]
        if x >= layout.SHORE_X:
            return None
        if superellipse_factor(x, z) <= 1.0:
            return None                      # inside the solid island pier

        floor = sea_floor_y(x, z)
        if feet[1] - radius < floor:
            return (0.0, floor + radius - feet[1], 0.0)
        return None


@dataclass(frozen=True)
class Roof:
    """The sloped ring slab; `roof_height_at` gives its top at (x, z)."""
    thickness: float

    def bounds(self):
        t = (layout.ROOF_OUTER_Y - layout.Y_DECK) / layout.SHELL_HEIGHT
        half_x = (layout.SHELL_BASE_HALF_X
                  + (layout.SHELL_TOP_HALF_X - layout.SHELL_BASE_HALF_X) * t
                  - layout.ROOF_INSET)
        half_z = (layout.SHELL_BASE_HALF_Z
                  + (layout.SHELL_TOP_HALF_Z - layout.SHELL_BASE_HALF_Z) * t
                  - layout.ROOF_INSET)
        return (-half_x, layout.ROOF_INNER_Y - self.thickness, -half_z,
                half_x, layout.ROOF_OUTER_Y, half_z)

    def push_out(self, feet, head, radius):
        x, z = feet[0], feet[2]
        if not roof_contains(x, z):
            return None
        top = roof_height_at(x, z)
        bottom = top - self.thickness
        low, high = feet[1] - radius, head[1] + radius
        if low >= top or high <= bottom:
            return None
        up = top - low
        down = high - bottom
        if up <= down:
            return (0.0, up, 0.0)
        return (0.0, -down, 0.0)


# ---------------------------------------------------------------- world
@dataclass(frozen=True)
class CollisionWorld:
    entries: tuple
    grid: dict
    large: tuple

    def resolve(self, position):
        eye = (float(position[0]), float(position[1]), float(position[2]))
        for _ in range(RESOLVE_PASSES):
            feet = (eye[0], eye[1] - FEET_OFFSET, eye[2])
            moved = False
            for collider, bounds in self._nearby(eye[0], eye[2]):
                if not _inside(bounds, eye, feet):
                    continue
                push = collider.push_out(feet, eye, BODY_RADIUS)
                if push is None:
                    continue
                eye = (eye[0] + push[0], eye[1] + push[1], eye[2] + push[2])
                feet = (eye[0], eye[1] - FEET_OFFSET, eye[2])
                moved = True
            if not moved:
                break
        return (float(eye[0]), float(eye[1]), float(eye[2]))

    def move(self, position, displacement):
        dx, dy, dz = displacement
        distance = hypot(hypot(dx, dy), dz)
        if distance <= 1e-9:
            return (float(position[0]), float(position[1]), float(position[2]))
        steps = max(1, int(ceil(distance / MAX_STEP)))
        step = (dx / steps, dy / steps, dz / steps)
        eye = (float(position[0]), float(position[1]), float(position[2]))
        for _ in range(steps):
            eye = self.resolve((eye[0] + step[0], eye[1] + step[1],
                                eye[2] + step[2]))
        return eye

    def _nearby(self, x, z):
        """Entries in the point's cell plus the always-tested large ones."""
        cell = (int(floor(x / GRID_CELL)), int(floor(z / GRID_CELL)))
        entries = self.grid.get(cell, ())
        if not self.large:
            return tuple(self.entries[index] for index in entries)
        if not entries:
            return tuple(self.entries[index] for index in self.large)
        # Both index lists are sorted, so merge to keep the original order.
        merged = []
        left = right = 0
        while left < len(entries) and right < len(self.large):
            if entries[left] < self.large[right]:
                merged.append(entries[left])
                left += 1
            else:
                merged.append(self.large[right])
                right += 1
        merged.extend(entries[left:])
        merged.extend(self.large[right:])
        return tuple(self.entries[index] for index in merged)


def _make_world(colliders):
    entries = tuple((c, c.bounds()) for c in colliders)
    cells = {}
    large = []
    for index, (_, bounds) in enumerate(entries):
        min_x, _, min_z, max_x, _, max_z = bounds
        x0 = int(floor((min_x - GRID_MARGIN) / GRID_CELL))
        x1 = int(floor((max_x + GRID_MARGIN) / GRID_CELL))
        z0 = int(floor((min_z - GRID_MARGIN) / GRID_CELL))
        z1 = int(floor((max_z + GRID_MARGIN) / GRID_CELL))
        if (x1 - x0 + 1) * (z1 - z0 + 1) > GRID_MAX_CELLS:
            large.append(index)
            continue
        for cell_x in range(x0, x1 + 1):
            for cell_z in range(z0, z1 + 1):
                cells.setdefault((cell_x, cell_z), []).append(index)

    grid = {cell: tuple(indices) for cell, indices in cells.items()}
    return CollisionWorld(entries, grid, tuple(large))


def _box_between(min_x, min_y, min_z, max_x, max_y, max_z):
    return Box(((min_x + max_x) * 0.5, (min_y + max_y) * 0.5,
                (min_z + max_z) * 0.5),
               ((max_x - min_x) * 0.5, (max_y - min_y) * 0.5,
                (max_z - min_z) * 0.5))


def _barrier(start, end, base_y, height, thickness=0.10):
    dx, dz = end[0] - start[0], end[1] - start[1]
    length = hypot(dx, dz)
    if length < 1e-6:
        return None
    return Box(((start[0] + end[0]) * 0.5, base_y + height * 0.5,
                (start[1] + end[1]) * 0.5),
               (length * 0.5, height * 0.5, thickness * 0.5),
               atan2(dz, dx))


# ---------------------------------------------------------------- builders
def ground_colliders():
    return [
        SeaFloor(),
        _box_between(layout.SHORE_X, world_bottom_y(), -1500.0,
                     layout.APRON_MAX_X, layout.Y_LAND, 1500.0),
        _box_between(layout.SHORE_X, world_bottom_y(), -layout.ESPLANADE_LENGTH * 0.5,
                     layout.SHORE_X + layout.ESPLANADE_DEPTH, layout.Y_DECK,
                     layout.ESPLANADE_LENGTH * 0.5),
        _box_between(layout.SHORE_X - 1.2, layout.DECK_WALL_BOTTOM, -1500.0,
                     layout.SHORE_X, layout.Y_DECK, 1500.0),
        _box_between(layout.DECK_HALF_X - 1.0,
                     layout.Y_DECK - layout.BRIDGE_THICKNESS,
                     -layout.BRIDGE_HALF_WIDTH, layout.SHORE_X + 0.5,
                     layout.Y_DECK, layout.BRIDGE_HALF_WIDTH),
        _box_between(-layout.PITCH_HALF_WIDTH, -1.0,
                     -layout.PITCH_HALF_LENGTH, layout.PITCH_HALF_WIDTH,
                     layout.Y_PITCH, layout.PITCH_HALF_LENGTH),
        _box_between(-(layout.PITCH_HALF_WIDTH + layout.RUNOFF_MARGIN), -1.0,
                     -(layout.PITCH_HALF_LENGTH + layout.RUNOFF_MARGIN),
                     layout.PITCH_HALF_WIDTH + layout.RUNOFF_MARGIN,
                     layout.Y_RUNOFF,
                     layout.PITCH_HALF_LENGTH + layout.RUNOFF_MARGIN),
    ]


def island_colliders():
    colliders = [Prism(layout.DECK_HALF_X, layout.DECK_HALF_Z,
                       layout.DECK_ROUNDNESS, layout.DECK_WALL_BOTTOM,
                       layout.Y_DECK)]

    spacing = layout.BRIDGE_LENGTH / (layout.BRIDGE_PIER_COUNT + 1)
    leg_height = layout.BRIDGE_PIER_TOP - layout.DECK_WALL_BOTTOM
    leg_y = layout.DECK_WALL_BOTTOM + leg_height * 0.5
    for index in range(1, layout.BRIDGE_PIER_COUNT + 1):
        x = layout.DECK_HALF_X + spacing * index
        for z in (-9.0, 9.0):
            colliders.append(Box((x, leg_y, z),
                                 (0.8, leg_height * 0.5, 0.8)))
        colliders.append(Box((x, layout.BRIDGE_PIER_TOP - 0.4, 0.0),
                             (0.6, 0.4, layout.BRIDGE_HALF_WIDTH - 1.0)))
    return colliders


def tunnel_board_collision(y, side_x, half_board):
    """The hoarding the corridor crosses, split either side of the gap."""
    half = 52.0
    gap = layout.TUNNEL_HALF_WIDTH
    piece = half - gap
    if piece <= 0.0:
        return []

    x = tunnel_sign() * side_x
    return [Box((x, y, side * (gap + half) * 0.5),
                (half_board, layout.BOARD_HEIGHT * 0.5, piece * 0.5))
            for side in (-1.0, 1.0)]


def tunnel_floor_collider():
    """A thin slab under the corridor, so the camera has a floor to stand on."""
    if not tunnel_active():
        return []

    inner, outer = tunnel_span()
    axis = tunnel_axis()
    centre = [0.0, layout.TUNNEL_FLOOR_Y - 0.05, 0.0]
    centre[axis] = (inner + outer) * 0.5
    size = [0.0, 0.05, 0.0]
    size[2 - axis] = layout.TUNNEL_HALF_WIDTH
    size[axis] = layout.STAND_BACK_DIST * 0.5
    return [Box(tuple(centre), tuple(size))]


def tunnel_soffit_collider():
    """A thin slab across the top of the corridor, matching the steel soffit.

    Every terrace row in the slot is open so the camera can walk through, which
    would otherwise leave a shaft up into the stand; this caps it.
    """
    if not tunnel_active():
        return []

    inner, outer = tunnel_span()
    axis = tunnel_axis()
    top = layout.TUNNEL_FLOOR_Y + layout.TUNNEL_HEIGHT
    centre = [0.0, top + 0.05, 0.0]
    centre[axis] = (inner + outer) * 0.5
    size = [0.0, 0.05, 0.0]
    size[2 - axis] = layout.TUNNEL_HALF_WIDTH
    size[axis] = layout.STAND_BACK_DIST * 0.5
    return [Box(tuple(centre), tuple(size))]


def stand_row_colliders(frame, centre_v, centre_y, half_y):
    """One row of steps, split in two where the tunnel punches through."""
    span = stand_straight_span(frame)
    depth = layout.ROW_DEPTH * 0.5
    columns = [(-span, span)]

    if (frame.name == layout.TUNNEL_SIDE
            and in_tunnel_xz(frame.to_world(0.0, centre_v, 0.0))):
        gap = layout.TUNNEL_HALF_WIDTH
        columns = [(-span, -gap), (gap, span)]

    boxes = []
    for u0, u1 in columns:
        if u1 - u0 <= 1e-6:
            continue
        x, _, z = frame.to_world((u0 + u1) * 0.5, centre_v, 0.0)
        along = (u1 - u0) * 0.5
        if abs(frame.outward[0]) > 0.5:          # this stand runs along Z
            size = (depth, half_y, along)
        else:
            size = (along, half_y, depth)
        boxes.append(Box((x, centre_y, z), size))
    return boxes


def stand_straight_span(frame):
    """Half length of the straight run between the rounded corners."""
    if abs(frame.outward[0]) > 0.5:
        return layout.STAND_FRONT_Z - BOWL_CORNER_RADIUS
    return layout.STAND_FRONT_X - BOWL_CORNER_RADIUS


STADIUM_CORNER_SEGMENTS = 6


def stadium_corner_colliders():
    """The four rounded bowl corners, as boxes turned along the arcs.

    The straight row boxes stop at the tangent points, so without these the
    camera could slip between them and the curved front barrier.
    """
    radius = BOWL_CORNER_RADIUS
    half_depth = layout.STAND_BACK_DIST * 0.5
    mid_radius = radius + half_depth
    base = layout.STAND_BASE_Y
    top = (base + layout.FRONT_BARRIER
           + (layout.STAND_ROWS - 1) * layout.ROW_RISE)
    centre_y = (base + top) * 0.5
    half_y = (top - base) * 0.5

    step = 0.5 * 3.141592653589793 / STADIUM_CORNER_SEGMENTS
    tangent_half = mid_radius * step * 0.5 + 0.40
    corner_x = layout.STAND_FRONT_X - radius
    corner_z = layout.STAND_FRONT_Z - radius

    boxes = []
    for sign_x in (-1.0, 1.0):
        for sign_z in (-1.0, 1.0):
            for index in range(STADIUM_CORNER_SEGMENTS):
                angle = (index + 0.5) * step
                x = sign_x * (corner_x + mid_radius * cos(angle))
                z = sign_z * (corner_z + mid_radius * sin(angle))
                yaw = atan2(sign_z * cos(angle), -sign_x * sin(angle))
                boxes.append(Box((x, centre_y, z),
                                 (tangent_half, half_y, half_depth + 0.40),
                                 yaw))
    return boxes


def stadium_colliders():
    colliders = []
    base = layout.STAND_BASE_Y
    barrier_top = base + layout.FRONT_BARRIER

    for frame in stand_frames():
        for row in range(layout.STAND_ROWS):
            centre_v = (row + 0.5) * layout.ROW_DEPTH
            top = barrier_top + row * layout.ROW_RISE
            centre_y = (base + top) * 0.5
            half_y = (top - base) * 0.5
            colliders += stand_row_colliders(frame, centre_v, centre_y, half_y)

    colliders += stadium_corner_colliders()

    board_y = layout.Y_RUNOFF + layout.BOARD_HEIGHT * 0.5
    half_board = layout.BOARD_THICKNESS * 0.5
    half_column = layout.BOARD_HEIGHT * 0.5
    side_x = layout.STAND_FRONT_X - 1.0
    end_z = layout.STAND_FRONT_Z - 1.0

    colliders.append(Box((-side_x, board_y, 0.0),
                         (half_board, half_column, 52.0)))
    colliders += tunnel_board_collision(board_y, side_x, half_board)
    colliders.append(Box((0.0, board_y, end_z),
                         (26.0, half_column, half_board)))
    colliders.append(Box((0.0, board_y, -end_z),
                         (26.0, half_column, half_board)))

    colliders += tunnel_floor_collider()
    colliders += tunnel_soffit_collider()

    post = layout.GOAL_POST * 0.5
    net_y = layout.Y_PITCH + layout.GOAL_HEIGHT * 0.5
    net_half_y = layout.GOAL_HEIGHT * 0.5
    net_half_depth = layout.GOAL_DEPTH * 0.5
    for side in (-1.0, 1.0):
        z = side * layout.PITCH_HALF_LENGTH
        for x in (-layout.GOAL_WIDTH * 0.5, layout.GOAL_WIDTH * 0.5):
            colliders.append(Box(
                (x, layout.Y_PITCH + layout.GOAL_HEIGHT * 0.5, z),
                (post, layout.GOAL_HEIGHT * 0.5 + post, post)))
        colliders.append(Box(
            (0.0, layout.Y_PITCH + layout.GOAL_HEIGHT, z),
            (layout.GOAL_WIDTH * 0.5 + post, post, post)))

        # The net itself, so the camera cannot walk out through the back.
        back_z = z + side * layout.GOAL_DEPTH
        middle_z = (z + back_z) * 0.5
        half = layout.GOAL_WIDTH * 0.5
        colliders.append(Box((0.0, net_y, back_z), (half, net_half_y, 0.05)))
        for x in (-half, half):
            colliders.append(Box((x, net_y, middle_z),
                                 (0.05, net_half_y, net_half_depth)))
        colliders.append(Box(
            (0.0, layout.Y_PITCH + layout.GOAL_HEIGHT, middle_z),
            (half, 0.05, net_half_depth)))

    for x, z in roof_column_points():
        top = roof_height_at(x, z) - layout.ROOF_THICKNESS
        colliders.append(Box((x, (layout.Y_DECK + top) * 0.5, z),
                             (0.3, (top - layout.Y_DECK) * 0.5, 0.3)))
    return colliders


def railing_colliders():
    colliders = []
    inset = layout.DECK_EDGE_INSET
    outline = perimeter_ring(layout.DECK_HALF_X - inset,
                             layout.DECK_HALF_Z - inset,
                             layout.DECK_ROUNDNESS, layout.DECK_SEGMENTS)
    count = max(8, round(ring_length(outline) / layout.RAIL_POST_SPACING))
    points = perimeter_ring(layout.DECK_HALF_X - inset,
                            layout.DECK_HALF_Z - inset,
                            layout.DECK_ROUNDNESS, count)
    for index in range(count):
        start = points[index]
        end = points[(index + 1) % count]
        if bridge_opening(start, end):
            continue
        barrier = _barrier(start, end, layout.Y_DECK, layout.RAIL_HEIGHT)
        if barrier is not None:
            colliders.append(barrier)

    z = layout.BRIDGE_HALF_WIDTH - 0.15
    x0 = layout.DECK_HALF_X + 1.0
    x1 = layout.SHORE_X - 0.5
    for side in (-1.0, 1.0):
        barrier = _barrier((x0, side * z), (x1, side * z),
                           layout.Y_DECK + 0.015, layout.RAIL_HEIGHT)
        if barrier is not None:
            colliders.append(barrier)

    x = layout.SHORE_X + 0.6
    half = layout.ESPLANADE_LENGTH * 0.5
    gap = layout.BRIDGE_HALF_WIDTH + 0.6
    for start_z, end_z in ((-half, -gap), (gap, half)):
        barrier = _barrier((x, start_z), (x, end_z), layout.Y_DECK,
                           layout.RAIL_HEIGHT)
        if barrier is not None:
            colliders.append(barrier)
    return colliders


def gate_colliders():
    colliders = []
    first, last = gate_range()
    top_y = gate_top()
    levels = len(shell_profile())

    for index in (first, last):
        for level in range(levels - 1):
            lower, y0, _, _ = shell_ring(level)
            upper, y1, _, _ = shell_ring(level + 1)
            if y0 >= top_y:
                break
            y1 = min(y1, top_y)
            count = len(lower)
            following = (index + 1) % count
            previous = (index - 1) % count
            tangent = _unit_2d(lower[following, 0] - lower[previous, 0],
                               lower[following, 1] - lower[previous, 1])
            radial = _unit_2d(lower[index, 0], lower[index, 1])
            offset = layout.GATE_POST_DEPTH * 0.5 - 0.03
            centre = ((lower[index, 0] + upper[index, 0]) * 0.5
                      + radial[0] * offset,
                      (y0 + y1) * 0.5,
                      (lower[index, 1] + upper[index, 1]) * 0.5
                      + radial[1] * offset)
            colliders.append(Box(
                centre,
                (layout.GATE_POST * 0.5, (y1 - y0) * 0.5,
                 layout.GATE_POST_DEPTH * 0.5),
                atan2(tangent[1], tangent[0])))

    points, y, _, _ = shell_ring(2)
    start, end = points[first], points[last]
    dx, dz = end[0] - start[0], end[1] - start[1]
    length = hypot(dx, dz)
    if length > 1e-6:
        colliders.append(Box(
            ((start[0] + end[0]) * 0.5, y + layout.GATE_LINTEL * 0.5,
             (start[1] + end[1]) * 0.5),
            (length * 0.5, layout.GATE_LINTEL * 0.5,
             layout.GATE_POST_DEPTH * 0.5),
            atan2(dz, dx)))

    points, y = shell_ring_at(layout.Y_DECK + layout.CANOPY_HEIGHT)
    indices = gate_indices(2)
    xs = [float(points[index, 0]) for index in indices]
    zs = [float(points[index, 1]) for index in indices]
    front_x = max(xs) + layout.CANOPY_DEPTH
    inner_x = min(xs)
    z_min, z_max = min(zs), max(zs)
    canopy_y = y - layout.CANOPY_THICKNESS * 0.5
    colliders.append(Box(
        ((inner_x + front_x) * 0.5, canopy_y, (z_min + z_max) * 0.5),
        ((front_x - inner_x) * 0.5, layout.CANOPY_THICKNESS * 0.5,
         (z_max - z_min) * 0.5)))

    column_top = y - layout.CANOPY_THICKNESS
    column_x = front_x - 0.8
    for z in (z_min + 0.6, z_max - 0.6):
        colliders.append(Box(
            (column_x, (layout.Y_DECK + column_top) * 0.5, z),
            (0.19, (column_top - layout.Y_DECK) * 0.5, 0.19)))
    return colliders


def floodlight_colliders():
    colliders = []
    base = layout.STAND_BASE_Y
    height = layout.FLOODLIGHT_HEIGHT + 0.10
    bank_y = height - 3.5

    for position, inward in floodlight_towers():
        x, z = position
        colliders.append(Box((x, base + height * 0.5 - 0.05, z),
                             (0.55, height * 0.5, 0.55)))
        along = (inward[2], 0.0, -inward[0])
        colliders.append(Box(
            lamp_offset(x, z, inward, 0.55, bank_y),
            (4.1, 1.7, 0.25), atan2(along[2], along[0])))
    return colliders


def street_furniture_colliders():
    colliders = []
    for x, z in lamp_positions():
        colliders.append(Cylinder(x, z, 0.07, layout.Y_DECK - 0.10,
                                  layout.Y_DECK + layout.LAMP_HEIGHT))
        colliders.append(Box((x, layout.Y_DECK + layout.LAMP_HEIGHT, z),
                             (0.18, 0.11, 0.18)))

    for x, z in flag_positions():
        base = layout.Y_DECK - 0.10
        colliders.append(Cylinder(x, z, 0.07, base,
                                  layout.Y_DECK + layout.FLAGPOLE_HEIGHT))
        centre_y = base + layout.FLAGPOLE_HEIGHT + 0.10 - 1.5 - 0.5
        colliders.append(Box((x - 0.75, centre_y, z),
                             (0.65, 1.5, 0.04)))

    for x, z in sakura_positions():
        colliders.append(Cylinder(x, z, 0.32, layout.Y_DECK - 0.10,
                                  layout.Y_DECK + 3.2))
    return colliders


def build_collision_world():
    """Every solid in the scene, in the same west-to-east build order."""
    colliders = []
    colliders += ground_colliders()        # sea, land, waterfront, bridge deck
    colliders += island_colliders()        # pier body and bridge legs
    colliders += stadium_colliders()       # terraces, boards, goals, columns
    colliders += railing_colliders()       # deck, bridge and waterfront rails
    colliders.append(Shell(
        layout.SHELL_BASE_HALF_X, layout.SHELL_BASE_HALF_Z,
        layout.SHELL_TOP_HALF_X, layout.SHELL_TOP_HALF_Z,
        layout.Y_DECK, layout.SHELL_HEIGHT, layout.SHELL_ROUNDNESS,
        layout.SHELL_TWIST_DEGREES, gate_top(), layout.GATE_HALF_WIDTH))
    colliders += gate_colliders()          # portal, lintel, canopy
    colliders.append(Roof(layout.ROOF_THICKNESS))
    colliders += floodlight_colliders()
    colliders += street_furniture_colliders()
    return _make_world(colliders)


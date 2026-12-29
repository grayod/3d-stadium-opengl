"""The football: a textured sphere with simple projectile physics."""

import numpy as np

from gfx import math3d
from gfx.mesh import make_sphere
from scene import layout

RADIUS = 0.11
GRAVITY = -9.81
GROUND = layout.Y_PITCH + RADIUS
RESTITUTION = 0.42
BOUNCE_FRICTION = 0.90
AIR_DRAG = 0.0        # aimed passes/shots are ballistic; drag made them fall short
POST_RESTITUTION = 0.55
NET_DAMPING = 5.0    # 1/s, the net kills the ball quickly
NET_GIVE = 0.22      # metres the net stretches before it holds
NET_STIFFNESS = 55.0 # spring back toward the goal
NET_NORMAL_DAMPING = 9.0   # absorbs the ball's outward speed


class Ball:
    def __init__(self, position=(0.0, GROUND, 0.0)):
        self.mesh = make_sphere(RADIUS)
        self.position = np.asarray(position, dtype=np.float64)
        self.velocity = np.zeros(3)
        self.spin = np.array([0.0, 0.0, 0.0, 1.0])   # xyzw
        self.flying = False

    def place(self, position, velocity=(0.0, 0.0, 0.0)):
        self.position = np.asarray(position, dtype=np.float64)
        self.velocity = np.asarray(velocity, dtype=np.float64)
        self.flying = bool(np.linalg.norm(self.velocity) > 0.1)

    def launch(self, target, flight_time):
        """Kick so the ball reaches `target` after `flight_time` seconds."""
        target = np.asarray(target, dtype=np.float64)
        flight_time = max(0.2, float(flight_time))
        velocity = (target - self.position) / flight_time
        velocity[1] -= 0.5 * GRAVITY * flight_time
        self.velocity = velocity
        self.flying = True

    def update(self, delta):
        if not self.flying and self.position[1] <= GROUND + 1e-4:
            return

        self.velocity[1] += GRAVITY * delta
        self.velocity *= max(0.0, 1.0 - AIR_DRAG * delta)
        self.position += self.velocity * delta

        if self.position[1] < GROUND:
            self.position[1] = GROUND
            if self.velocity[1] < 0.0:
                self.velocity[1] = -self.velocity[1] * RESTITUTION
                if self.velocity[1] < 0.9:
                    self.velocity[1] = 0.0
            self.velocity[0] *= BOUNCE_FRICTION
            self.velocity[2] *= BOUNCE_FRICTION

        speed = float(np.linalg.norm(self.velocity[[0, 2]]))
        if speed > 1e-4:
            axis = np.array([self.velocity[2], 0.0, -self.velocity[0]]) / speed
            angle = speed * delta / RADIUS
            self.spin = _quaternion_multiply(
                _axis_angle(axis, angle), self.spin)
        _collide_goal(self, delta)
        if speed < 0.05 and abs(self.velocity[1]) < 0.05:
            self.flying = False

    def model_matrix(self):
        return (math3d.translation(*self.position)
                @ math3d.quaternion_to_matrix(self.spin))


def _collide_goal(ball, delta):
    """Goal frame (posts, crossbar) and net for both goals."""
    half = layout.GOAL_WIDTH * 0.5
    post = layout.GOAL_POST * 0.5
    base = layout.Y_PITCH
    top = base + layout.GOAL_HEIGHT

    for side in (-1.0, 1.0):
        line = side * layout.PITCH_HALF_LENGTH
        for x in (-half, half):
            _collide_vertical_post(ball, x, line, base, top, post)
        _collide_crossbar(ball, line, top, half, post)
        _confine_to_net(ball, side, delta)


def _collide_vertical_post(ball, x, z, base, top, radius):
    if not base - RADIUS <= ball.position[1] <= top + RADIUS:
        return
    dx = ball.position[0] - x
    dz = ball.position[2] - z
    distance = float(np.hypot(dx, dz))
    minimum = RADIUS + radius
    if distance >= minimum:
        return
    if distance < 1e-9:
        dx, dz, distance = 1.0, 0.0, 1.0
    nx, nz = dx / distance, dz / distance
    ball.position[0] = x + nx * minimum
    ball.position[2] = z + nz * minimum
    normal_speed = ball.velocity[0] * nx + ball.velocity[2] * nz
    if normal_speed < 0.0:
        ball.velocity[0] -= (1.0 + POST_RESTITUTION) * normal_speed * nx
        ball.velocity[2] -= (1.0 + POST_RESTITUTION) * normal_speed * nz


def _collide_crossbar(ball, z, top, half, radius):
    if abs(ball.position[0]) > half + radius:
        return
    dy = ball.position[1] - top
    dz = ball.position[2] - z
    distance = float(np.hypot(dy, dz))
    minimum = RADIUS + radius
    if distance >= minimum:
        return
    if distance < 1e-9:
        dy, dz, distance = 0.0, 1.0, 1.0
    ny, nz = dy / distance, dz / distance
    ball.position[1] = top + ny * minimum
    ball.position[2] = z + nz * minimum
    normal_speed = ball.velocity[1] * ny + ball.velocity[2] * nz
    if normal_speed < 0.0:
        ball.velocity[1] -= (1.0 + POST_RESTITUTION) * normal_speed * ny
        ball.velocity[2] -= (1.0 + POST_RESTITUTION) * normal_speed * nz


def _confine_to_net(ball, side, delta):
    """The net catches the ball instead of stopping it like a wall.

    Each panel gives up to NET_GIVE metres, springs back and damps hard, so a
    shot visibly presses into the net before dropping.
    """
    front = side * layout.PITCH_HALF_LENGTH
    back = front + side * layout.GOAL_DEPTH
    half = layout.GOAL_WIDTH * 0.5
    base = layout.Y_PITCH
    top = base + layout.GOAL_HEIGHT

    behind = (ball.position[2] - front) * side
    if behind <= 0.0:
        return
    if abs(ball.position[0]) > half + NET_GIVE + RADIUS:
        return
    if ball.position[1] > top + NET_GIVE + RADIUS:
        return

    _net_plane(ball, 2, side, back - side * RADIUS, delta)      # back panel
    _net_plane(ball, 0, 1.0, half - RADIUS, delta)              # right panel
    _net_plane(ball, 0, -1.0, -half + RADIUS, delta)            # left panel
    _net_plane(ball, 1, 1.0, top - RADIUS, delta)               # roof panel

    ball.velocity *= max(0.0, 1.0 - NET_DAMPING * delta)


def _net_plane(ball, axis, outward, limit, delta):
    """One springy, damped net panel with a hard stop at NET_GIVE."""
    penetration = (ball.position[axis] - limit) * outward
    if penetration <= 0.0:
        return

    give = min(penetration, NET_GIVE)
    ball.velocity[axis] -= outward * NET_STIFFNESS * give * delta

    outward_speed = ball.velocity[axis] * outward
    if outward_speed > 0.0:
        ball.velocity[axis] -= (outward * outward_speed
                                * min(1.0, NET_NORMAL_DAMPING * delta))

    if penetration > NET_GIVE:
        ball.position[axis] = limit + outward * NET_GIVE
        if ball.velocity[axis] * outward > 0.0:
            ball.velocity[axis] *= -0.1


def _axis_angle(axis, angle):
    half = angle * 0.5
    sine = float(np.sin(half))
    return np.array([axis[0] * sine, axis[1] * sine, axis[2] * sine,
                     float(np.cos(half))])


def _quaternion_multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])

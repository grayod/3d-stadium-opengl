"""Free-fly camera driven by the keyboard and the left mouse button."""

import math

import glfw
import numpy as np

from gfx import math3d

NEAR_PLANE = 0.5
FAR_PLANE = 20000.0
PITCH_LIMIT = 89.0
MOUSE_SENSITIVITY = 0.16
KEY_LOOK_SPEED = 95.0          # degrees per second with the arrow keys

# Smoothness. Frame spikes are clamped so a slow frame cannot teleport the
# camera; movement accelerates and eases out; mouse look is damped so raw
# per-frame cursor jitter does not shake the view.
MAX_DELTA = 0.05               # seconds; ignore anything slower than 20 fps
MOVE_RESPONSIVENESS = 14.0     # 1/s; how quickly velocity reaches target
MOUSE_RESPONSIVENESS = 22.0    # 1/s; how quickly pending look catches up


class Camera:
    def __init__(self, position, yaw_degrees, pitch_degrees, fov=55.0):
        self.position = np.asarray(position, dtype=np.float64)
        self.yaw = float(yaw_degrees)
        self.pitch = float(pitch_degrees)
        self.fov = float(fov)
        self.speed = 30.0
        self.aspect = 16.0 / 9.0
        self.last_cursor = None
        self._view_projection = None      # cached for one frame

        # Kept in float64 so tiny per-frame steps accumulate cleanly.
        self.position = np.asarray(self.position, dtype=np.float64)
        self.velocity = np.zeros(3, dtype=np.float64)
        self.mouse_pending = np.zeros(2, dtype=np.float64)

    def forward(self):
        yaw = math.radians(self.yaw)
        pitch = math.radians(self.pitch)
        return math3d.normalize((
            -math.sin(yaw) * math.cos(pitch),
            math.sin(pitch),
            -math.cos(yaw) * math.cos(pitch),
        ))

    def right(self):
        return math3d.normalize(np.cross(self.forward(), (0.0, 1.0, 0.0)))

    def up(self):
        return np.cross(self.right(), self.forward())

    def view_matrix(self):
        return math3d.look_at(self.position, self.position + self.forward())

    def projection_matrix(self):
        return math3d.perspective(self.fov, self.aspect, NEAR_PLANE, FAR_PLANE)

    def view_projection(self):
        # Every draw pass asks for this; rebuild it only after the camera moved.
        if self._view_projection is None:
            self._view_projection = self.projection_matrix() @ self.view_matrix()
        return self._view_projection

    def invalidate_view_projection(self):
        self._view_projection = None


def create_camera():
    """Start offshore and high, looking at the glass wall from the sea.

    One frame shows the order the project is built in: water, the island pier,
    the glass envelope, and the bridge leading away to the land.
    """
    return Camera(position=(-255.0, 50.0, -185.0),
                  yaw_degrees=-128.0, pitch_degrees=-7.0)


def update_viewport(camera, width, height):
    camera.aspect = max(1e-3, width / max(1, height))
    camera.invalidate_view_projection()


def _pressed(window, key):
    return glfw.get_key(window, key) == glfw.PRESS


def update_camera(camera, window, delta, collision=None):
    """Smooth, frame-rate independent free-fly movement.

    A frame spike can no longer push the camera across the scene, key presses
    accelerate instead of snapping, and collision resolution receives short
    substeps through `CollisionWorld.move`.
    """
    delta = max(0.0, min(float(delta), MAX_DELTA))

    if _pressed(window, glfw.KEY_ESCAPE):
        glfw.set_window_should_close(window, True)

    speed = camera.speed
    if _pressed(window, glfw.KEY_LEFT_SHIFT):
        speed *= 4.0
    if _pressed(window, glfw.KEY_LEFT_CONTROL):
        speed *= 0.25

    forward = np.asarray(camera.forward(), dtype=np.float64)
    right = np.asarray(camera.right(), dtype=np.float64)
    up = np.array((0.0, 1.0, 0.0), dtype=np.float64)

    move = np.zeros(3, dtype=np.float64)
    if _pressed(window, glfw.KEY_W):
        move += forward
    if _pressed(window, glfw.KEY_S):
        move -= forward
    if _pressed(window, glfw.KEY_D):
        move += right
    if _pressed(window, glfw.KEY_A):
        move -= right
    if _pressed(window, glfw.KEY_E):
        move += up
    if _pressed(window, glfw.KEY_Q):
        move -= up

    if np.linalg.norm(move) > 1e-9:
        target_velocity = move / np.linalg.norm(move) * speed
    else:
        target_velocity = np.zeros(3, dtype=np.float64)

    # Ease velocity toward the requested velocity; easing back out is the same
    # blend towards zero, so stopping is as smooth as starting.
    blend = 1.0 - math.exp(-MOVE_RESPONSIVENESS * delta)
    camera.velocity += (target_velocity - camera.velocity) * blend

    displacement = camera.velocity * delta
    if np.linalg.norm(displacement) > 1e-9:
        if collision is None:
            camera.position = camera.position + displacement
        else:
            eye = collision.move(tuple(camera.position), tuple(displacement))
            camera.position = np.asarray(eye, dtype=np.float64)
    elif collision is not None:
        eye = collision.resolve(tuple(camera.position))
        camera.position = np.asarray(eye, dtype=np.float64)

    update_look(camera, window, delta)
    camera.invalidate_view_projection()


def update_look(camera, window, delta):
    update_arrow_key_look(camera, window, delta)
    update_mouse_look(camera, window, delta)
    camera.invalidate_view_projection()


def update_arrow_key_look(camera, window, delta):
    """Arrow keys turn the view; WASD is what actually moves the camera."""
    speed = KEY_LOOK_SPEED
    if _pressed(window, glfw.KEY_LEFT_SHIFT):
        speed *= 2.5

    step = speed * delta

    if _pressed(window, glfw.KEY_LEFT):
        camera.yaw += step
    if _pressed(window, glfw.KEY_RIGHT):
        camera.yaw -= step
    if _pressed(window, glfw.KEY_UP):
        camera.pitch += step
    if _pressed(window, glfw.KEY_DOWN):
        camera.pitch -= step

    camera.pitch = clamp_pitch(camera.pitch)


def update_mouse_look(camera, window, delta):
    """Damped mouse look: raw cursor jitter is queued, not applied raw."""
    x, y = glfw.get_cursor_pos(window)
    dragging = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS

    if dragging:
        if camera.last_cursor is not None:
            camera.mouse_pending[0] += x - camera.last_cursor[0]
            camera.mouse_pending[1] += y - camera.last_cursor[1]
        camera.last_cursor = (x, y)
    else:
        camera.last_cursor = None

    delta = max(0.0, min(float(delta), MAX_DELTA))
    amount = 1.0 - math.exp(-MOUSE_RESPONSIVENESS * delta)
    apply_x = camera.mouse_pending[0] * amount
    apply_y = camera.mouse_pending[1] * amount
    camera.mouse_pending[0] -= apply_x
    camera.mouse_pending[1] -= apply_y

    camera.yaw -= apply_x * MOUSE_SENSITIVITY
    camera.pitch = clamp_pitch(camera.pitch - apply_y * MOUSE_SENSITIVITY)
    camera.invalidate_view_projection()


def clamp_pitch(pitch):
    return max(-PITCH_LIMIT, min(PITCH_LIMIT, pitch))

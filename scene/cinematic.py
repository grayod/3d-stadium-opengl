"""Automatic drone-style camera tour for the presentation.

Press C to start or stop it. While it runs the camera ignores input (Esc still
quits) and follows a smooth spline through the shots below:

    over the sea -> descend -> footbridge -> entrance gate -> concourse
    -> tunnel -> pitch -> the match -> climb out -> back over the sea.

The path is a time-aware Catmull-Rom (Hermite) spline, so it is continuous in
position and velocity, and each shot also carries its own field of view.
"""

import math

import numpy as np

# (seconds, eye position, look-at target, vertical fov in degrees)
SHOTS = (
    # wide establishing shot from the sea
    (0.0,   (-520.0, 180.0, -330.0), (0.0, 20.0, 0.0),     62.0),
    (6.0,   (-340.0, 100.0, -230.0), (0.0, 20.0, 0.0),     60.0),
    # swing around toward the waterfront and the bridge
    (12.0,  (-140.0, 55.0, -130.0),  (30.0, 12.0, 0.0),    58.0),
    (17.0,  (60.0, 32.0, -70.0),     (85.0, 8.0, 0.0),     56.0),
    (21.5,  (130.0, 18.0, -14.0),    (92.0, 6.0, 0.0),     52.0),
    # line up with the entrance and drop to gate height
    (25.5,  (92.0, 6.5, 0.0),        (60.0, 3.5, 0.0),     48.0),
    (28.5,  (70.0, 3.2, 0.0),        (40.0, 2.2, 0.0),     45.0),
    # through the tunnel
    (31.0,  (55.0, 2.4, 0.0),        (30.0, 2.0, 0.0),     45.0),
    (33.5,  (34.0, 2.6, 2.0),        (10.0, 2.2, 18.0),    52.0),
    # onto the pitch, toward the match
    (37.0,  (22.0, 5.5, 12.0),       (-4.0, 1.6, 30.0),    55.0),
    (41.0,  (-6.0, 3.2, 20.0),       (-8.0, 1.2, 34.0),    50.0),
    (45.0,  (-24.0, 10.0, 10.0),     (0.0, 1.0, 28.0),     55.0),
    # climb out of the bowl and head back out to sea
    (50.0,  (-10.0, 30.0, 14.0),     (-30.0, 8.0, 0.0),    60.0),
    (55.0,  (-110.0, 42.0, -30.0),   (-200.0, 5.0, 0.0),   60.0),
    (60.0,  (-260.0, 30.0, -90.0),   (-600.0, -8.0, -200.0), 65.0),
    (66.0,  (-420.0, 18.0, -140.0),  (-900.0, -20.0, -400.0), 68.0),
)

HOLD_SECONDS = 3.0      # stay on the last shot before giving control back
REST_FOV = 55.0
SPEEDS = (1.0, 2.0, 3.0, 4.0)   # cycled with the backslash key


def _tangent(points, times, index):
    """Finite-difference tangent, scaled by the surrounding time span."""
    if index == 0:
        before, after = 0, 1
    elif index == len(points) - 1:
        before, after = index - 1, index
    else:
        before, after = index - 1, index + 1
    span = max(float(times[after] - times[before]), 1e-6)
    return (points[after] - points[before]) / span


def _hermite(points, times, t):
    """Evaluate the time-aware Catmull-Rom spline through `points` at time t."""
    if t <= times[0]:
        return points[0].copy()
    if t >= times[-1]:
        return points[-1].copy()

    index = int(np.searchsorted(times, t, side="right") - 1)
    index = min(index, len(times) - 2)
    t0, t1 = float(times[index]), float(times[index + 1])
    span = max(t1 - t0, 1e-6)
    u = (t - t0) / span

    h00 = 2.0 * u ** 3 - 3.0 * u ** 2 + 1.0
    h10 = u ** 3 - 2.0 * u ** 2 + u
    h01 = -2.0 * u ** 3 + 3.0 * u ** 2
    h11 = u ** 3 - u ** 2

    m0 = _tangent(points, times, index)
    m1 = _tangent(points, times, index + 1)
    return (h00 * points[index] + h10 * span * m0
            + h01 * points[index + 1] + h11 * span * m1)


def sample(t):
    """Eye position, look-at target and fov at time t."""
    times = np.array([shot[0] for shot in SHOTS], dtype=np.float64)
    eyes = np.array([shot[1] for shot in SHOTS], dtype=np.float64)
    targets = np.array([shot[2] for shot in SHOTS], dtype=np.float64)
    fovs = np.array([shot[3] for shot in SHOTS], dtype=np.float64)
    return (_hermite(eyes, times, t),
            _hermite(targets, times, t),
            float(_hermite(fovs, times, t)))


def look_angles(eye, target):
    """Yaw and pitch in degrees for the camera's forward convention."""
    direction = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    direction /= max(float(np.linalg.norm(direction)), 1e-9)
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, float(direction[1])))))
    yaw = math.degrees(math.atan2(-float(direction[0]), -float(direction[2])))
    return yaw, pitch


class Cinematic:
    """Playback state of the tour."""

    def __init__(self):
        self.active = False
        self.time = 0.0
        self.speed_index = 0

    @property
    def duration(self):
        return SHOTS[-1][0]

    @property
    def speed(self):
        return SPEEDS[self.speed_index]

    def cycle_speed(self):
        """1x -> 2x -> 3x -> 4x -> 1x."""
        self.speed_index = (self.speed_index + 1) % len(SPEEDS)

    def toggle(self, camera):
        if self.active:
            self.stop(camera)
        else:
            self.start(camera)
        return self.active

    def start(self, camera):
        self.active = True
        self.time = 0.0
        camera.velocity[:] = 0.0
        camera.mouse_pending[:] = 0.0

    def stop(self, camera):
        self.active = False
        camera.velocity[:] = 0.0
        camera.fov = REST_FOV
        camera.invalidate_view_projection()

    def update(self, delta, camera):
        """Advance the tour. Returns False once it has finished."""
        if not self.active:
            return False
        self.time += delta * self.speed
        if self.time > self.duration + HOLD_SECONDS:
            self.stop(camera)
            return False

        eye, target, fov = sample(min(self.time, self.duration))
        camera.position[:] = eye
        camera.yaw, camera.pitch = look_angles(eye, target)
        camera.fov = fov
        camera.invalidate_view_projection()
        return True

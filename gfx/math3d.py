"""Minimal column-vector matrix maths for OpenGL 3.3 (metres, Y up)."""

import math

import numpy as np

F32 = np.float32


def identity():
    return np.identity(4, dtype=F32)


def translation(x, y, z):
    m = identity()
    m[0, 3] = x
    m[1, 3] = y
    m[2, 3] = z
    return m


def scaling(x, y, z):
    m = identity()
    m[0, 0] = x
    m[1, 1] = y
    m[2, 2] = z
    return m


def rotation_x(degrees):
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    m = identity()
    m[1, 1] = c
    m[1, 2] = -s
    m[2, 1] = s
    m[2, 2] = c
    return m


def rotation_y(degrees):
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    m = identity()
    m[0, 0] = c
    m[0, 2] = s
    m[2, 0] = -s
    m[2, 2] = c
    return m


def perspective(fov_degrees, aspect, near, far):
    """Right-handed perspective, camera looks down -Z."""
    f = 1.0 / math.tan(math.radians(fov_degrees) * 0.5)
    m = np.zeros((4, 4), dtype=F32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def look_at(eye, target, up=(0.0, 1.0, 0.0)):
    eye = np.asarray(eye, dtype=F32)
    target = np.asarray(target, dtype=F32)
    up = np.asarray(up, dtype=F32)

    forward = normalize(target - eye)
    side = normalize(np.cross(forward, up))
    top = np.cross(side, forward)

    m = identity()
    m[0, :3] = side
    m[1, :3] = top
    m[2, :3] = -forward
    m[0, 3] = -np.dot(side, eye)
    m[1, 3] = -np.dot(top, eye)
    m[2, 3] = np.dot(forward, eye)
    return m


def normalize(vector):
    vector = np.asarray(vector, dtype=F32)
    length = np.linalg.norm(vector)
    return vector / length if length > 1e-9 else vector


def normal_matrix(model):
    """Inverse-transpose of the upper 3x3, for non-uniform scaling."""
    return np.linalg.inv(model[:3, :3]).T.astype(F32)


def orthographic(width, height, near, far):
    """Centred orthographic projection for directional light shadows."""
    m = identity()
    m[0, 0] = 2.0 / width
    m[1, 1] = 2.0 / height
    m[2, 2] = -2.0 / (far - near)
    m[2, 3] = -(far + near) / (far - near)
    return m


def quaternion_to_matrix(quaternion):
    """glTF quaternion [x, y, z, w] -> 4x4 rotation matrix."""
    x, y, z, w = (float(v) for v in quaternion)
    length = math.sqrt(x * x + y * y + z * z + w * w)
    if length < 1e-9:
        return identity()
    x, y, z, w = x / length, y / length, z / length, w / length

    m = identity()
    m[0, 0] = 1.0 - 2.0 * (y * y + z * z)
    m[0, 1] = 2.0 * (x * y - z * w)
    m[0, 2] = 2.0 * (x * z + y * w)
    m[1, 0] = 2.0 * (x * y + z * w)
    m[1, 1] = 1.0 - 2.0 * (x * x + z * z)
    m[1, 2] = 2.0 * (y * z - x * w)
    m[2, 0] = 2.0 * (x * z - y * w)
    m[2, 1] = 2.0 * (y * z + x * w)
    m[2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return m


def compose_trs(translation_vector, quaternion, scale):
    """glTF TRS -> matrix: T @ R @ S."""
    t = tuple(float(v) for v in translation_vector)
    return (translation(t[0], t[1], t[2])
            @ quaternion_to_matrix(quaternion)
            @ scaling(float(scale[0]), float(scale[1]), float(scale[2])))

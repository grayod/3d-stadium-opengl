"""Static random point clouds for weather, animated entirely on the GPU.

Each point only stores a seed in [0,1)^3. The vertex shader wraps it inside a
box that follows the camera, so a few thousand points cover the whole scene
forever without any CPU updates or respawning. Snow and rain share the same
cloud layout and differ only in their shaders.
"""

import ctypes

import numpy as np
import OpenGL.GL as gl

FLOATS_PER_POINT = 3
BYTES_PER_POINT = FLOATS_PER_POINT * 4


class PointCloud:
    def __init__(self, seeds):
        self.count = len(seeds)

        self.vao = gl.glGenVertexArrays(1)
        self.vbo = gl.glGenBuffers(1)

        data = np.ascontiguousarray(seeds, dtype=np.float32).tobytes()

        gl.glBindVertexArray(self.vao)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.vbo)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, len(data), data, gl.GL_STATIC_DRAW)
        gl.glVertexAttribPointer(0, 3, gl.GL_FLOAT, gl.GL_FALSE, BYTES_PER_POINT,
                                 ctypes.c_void_p(0))
        gl.glEnableVertexAttribArray(0)
        gl.glBindVertexArray(0)

    def draw(self):
        gl.glBindVertexArray(self.vao)
        gl.glDrawArrays(gl.GL_POINTS, 0, self.count)
        gl.glBindVertexArray(0)


def make_snowfall(count, seed=7):
    rng = np.random.default_rng(seed)
    return PointCloud(rng.random((count, 3)).astype(np.float32))


def make_rainfall(count, seed=11):
    """Rain drops are the same seed cloud; only the shader differs."""
    rng = np.random.default_rng(seed)
    return PointCloud(rng.random((count, 3)).astype(np.float32))

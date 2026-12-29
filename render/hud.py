"""The bottom-left caption: clock and time speed, drawn over the scene.

One interleaved buffer of coloured quads (a translucent panel, then one quad
per lit font pixel). It is only re-uploaded when the text or the window size
changes, so ticking minutes cost nothing.
"""

import ctypes

import numpy as np
import OpenGL.GL as gl

from gfx.font import iter_quads, text_height, text_width

FLOATS_PER_VERTEX = 6            # x, y, r, g, b, a
BYTES_PER_VERTEX = FLOATS_PER_VERTEX * 4


PANEL_COLOR = (0.02, 0.03, 0.05, 0.42)
TEXT_COLOR = (0.93, 0.96, 1.00, 0.96)


class Hud:
    def __init__(self, program):
        self.program = program
        self.caption = None
        self.viewport = None
        self.vertex_count = 0

        self.vao = gl.glGenVertexArrays(1)
        self.vbo = gl.glGenBuffers(1)

        gl.glBindVertexArray(self.vao)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.vbo)

        gl.glVertexAttribPointer(0, 2, gl.GL_FLOAT, gl.GL_FALSE, BYTES_PER_VERTEX,
                                 ctypes.c_void_p(0))
        gl.glEnableVertexAttribArray(0)
        gl.glVertexAttribPointer(1, 4, gl.GL_FLOAT, gl.GL_FALSE, BYTES_PER_VERTEX,
                                 ctypes.c_void_p(8))
        gl.glEnableVertexAttribArray(1)

        gl.glBindVertexArray(0)

    def draw(self, caption, width, height, fps=None):
        if width <= 0 or height <= 0:
            return

        if fps is not None:
            caption = f"{caption}   {fps:.0f} fps"

        if caption != self.caption or (width, height) != self.viewport:
            self.upload(caption, width, height)

        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)

        self.program.use()
        gl.glBindVertexArray(self.vao)
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, self.vertex_count)
        gl.glBindVertexArray(0)

        gl.glDisable(gl.GL_BLEND)
        gl.glEnable(gl.GL_DEPTH_TEST)

    def upload(self, caption, width, height):
        vertices = build_vertices(caption, width, height)
        data = vertices.tobytes()

        gl.glBindVertexArray(self.vao)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.vbo)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, len(data), data, gl.GL_DYNAMIC_DRAW)
        gl.glBindVertexArray(0)

        self.vertex_count = vertices.size // FLOATS_PER_VERTEX
        self.caption = caption
        self.viewport = (width, height)


def create_hud(program):
    return Hud(program)


def text_scale_for(height):
    """Keep the caption the same apparent size on any monitor."""
    return max(3, round(height / 180))


def layout_for(height):
    """Text scale, margins and panel padding, all derived from the viewport."""
    scale = text_scale_for(height)
    return scale, round(height * 0.031), round(height * 0.029), round(scale * 2.4)


def build_vertices(caption, width, height):
    """Panel + text quads, converted to normalised device coordinates."""
    scale, margin_x, margin_y, padding = layout_for(height)
    text_w = text_width(caption, scale)
    text_h = text_height(scale)

    left = margin_x
    bottom = margin_y
    right = left + text_w
    top = bottom + text_h

    vertices = []
    add_quad(vertices, left - padding, bottom - padding,
             right + padding, top + padding, PANEL_COLOR, width, height)

    for x0, y0, x1, y1 in iter_quads(caption, left, bottom, scale):
        add_quad(vertices, x0, y0, x1, y1, TEXT_COLOR, width, height)

    return np.asarray(vertices, dtype=np.float32)


def add_quad(out, x0, y0, x1, y1, color, width, height):
    nx0 = 2.0 * x0 / width - 1.0
    nx1 = 2.0 * x1 / width - 1.0
    ny0 = 2.0 * y0 / height - 1.0
    ny1 = 2.0 * y1 / height - 1.0

    r, g, b, a = color
    for x, y in ((nx0, ny0), (nx1, ny0), (nx1, ny1),
                 (nx0, ny0), (nx1, ny1), (nx0, ny1)):
        out.extend((x, y, r, g, b, a))

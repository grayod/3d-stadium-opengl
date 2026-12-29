"""Directional sun shadows with one depth map.

The map is rebuilt every frame from the sun direction. Only opaque lit geometry
is rendered into it; water, glass and emissive-only props are skipped.
"""

import numpy as np
import OpenGL.GL as gl

from gfx import math3d
from scene.atmosphere import body_visibility

DEPTH_COMPONENT24 = 0x81A6


class ShadowMap:
    def __init__(self, size=2048):
        self.size = size
        self.fbo = gl.glGenFramebuffers(1)
        self.texture = gl.glGenTextures(1)

        gl.glBindTexture(gl.GL_TEXTURE_2D, self.texture)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, DEPTH_COMPONENT24, size, size, 0,
                        gl.GL_DEPTH_COMPONENT, gl.GL_FLOAT, None)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER,
                           gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER,
                           gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S,
                           gl.GL_CLAMP_TO_BORDER)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T,
                           gl.GL_CLAMP_TO_BORDER)
        gl.glTexParameterfv(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_BORDER_COLOR,
                            (1.0, 1.0, 1.0, 1.0))
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_COMPARE_MODE,
                           gl.GL_NONE)

        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo)
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_DEPTH_ATTACHMENT,
                                  gl.GL_TEXTURE_2D, self.texture, 0)
        gl.glDrawBuffer(gl.GL_NONE)
        gl.glReadBuffer(gl.GL_NONE)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
        gl.glDrawBuffer(gl.GL_BACK)
        gl.glReadBuffer(gl.GL_BACK)


def sun_shadow_view_proj(atmosphere, extent=320.0, distance=300.0,
                         near=1.0, far=700.0):
    """Orthographic light matrix for the sun, or None when the sun is down."""
    sun = np.asarray(atmosphere.sun_direction, dtype=np.float32)
    if (atmosphere.palette.sun_intensity <= 0.01
            or body_visibility(sun) <= 0.001):
        return None

    target = np.zeros(3, dtype=np.float32)
    eye = target + sun * distance
    up = np.array((0.0, 1.0, 0.0), dtype=np.float32)
    if abs(float(sun[1])) > 0.95:
        up = np.array((0.0, 0.0, 1.0), dtype=np.float32)

    view = math3d.look_at(eye, target, up)
    projection = math3d.orthographic(extent, extent, near, far)
    return (projection @ view).astype(np.float32)

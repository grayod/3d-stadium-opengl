"""Offscreen colour+depth target used for render scaling.

The scene is drawn at a fraction of the window resolution into this
framebuffer, then blitted (and stretched) to the window. The HUD is drawn
afterwards at full resolution, so text stays crisp while the world gets
cheaper to shade.
"""

import OpenGL.GL as gl


class RenderTarget:
    """One colour texture + depth renderbuffer, resized on demand."""

    def __init__(self):
        self.fbo = gl.glGenFramebuffers(1)
        self.color = gl.glGenTextures(1)
        self.depth = gl.glGenRenderbuffers(1)
        self.size = (0, 0)

        gl.glBindTexture(gl.GL_TEXTURE_2D, self.color)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S,
                           gl.GL_CLAMP_TO_EDGE)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T,
                           gl.GL_CLAMP_TO_EDGE)
        gl.glBindTexture(gl.GL_TEXTURE_2D, 0)

        # A renderbuffer must have storage before it can be attached.
        gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, self.depth)
        gl.glRenderbufferStorage(gl.GL_RENDERBUFFER, gl.GL_DEPTH_COMPONENT24,
                                 1, 1)
        gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, 0)

        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo)
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0,
                                  gl.GL_TEXTURE_2D, self.color, 0)
        gl.glFramebufferRenderbuffer(gl.GL_FRAMEBUFFER, gl.GL_DEPTH_ATTACHMENT,
                                     gl.GL_RENDERBUFFER, self.depth)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)

    def bind(self, width, height):
        """Make this the draw target, reallocating if the size changed."""
        width = max(1, int(width))
        height = max(1, int(height))
        if (width, height) != self.size:
            self._resize(width, height)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo)

    def _resize(self, width, height):
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.color)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, width, height, 0,
                        gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, None)
        gl.glBindTexture(gl.GL_TEXTURE_2D, 0)

        gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, self.depth)
        gl.glRenderbufferStorage(gl.GL_RENDERBUFFER, gl.GL_DEPTH_COMPONENT24,
                                 width, height)
        gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, 0)

        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo)
        status = gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER)
        if status != gl.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError(f"render target incomplete (0x{status:x})")
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
        self.size = (width, height)

    def blit_to_screen(self, width, height):
        """Stretch the rendered image onto the window framebuffer."""
        gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, self.fbo)
        gl.glBindFramebuffer(gl.GL_DRAW_FRAMEBUFFER, 0)
        gl.glBlitFramebuffer(0, 0, self.size[0], self.size[1],
                            0, 0, int(width), int(height),
                            gl.GL_COLOR_BUFFER_BIT, gl.GL_LINEAR)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)

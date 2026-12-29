"""Window creation and the one-time OpenGL setup."""

import os

import glfw
import OpenGL.GL as gl

WIDTH = 1600
HEIGHT = 900
TITLE = "Stadium by the Sea"


def create_window():
    pin_glfw_platform()

    if not glfw.init():
        raise RuntimeError("could not initialise GLFW")

    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    # 4x MSAA was the single largest cost on the UHD 600. The scene is dense
    # enough that the aliasing is acceptable; render scale is the better lever.
    glfw.window_hint(glfw.SAMPLES, 0)

    window = glfw.create_window(WIDTH, HEIGHT, TITLE, None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("could not create an OpenGL 3.3 window")

    glfw.make_context_current(window)
    glfw.swap_interval(1)
    verify_context()
    return window


def pin_glfw_platform():
    """Keep GLFW on the same backend PyOpenGL chose.

    GLFW 3.4+ prefers Wayland on a Wayland session, which would give an EGL
    context while PyOpenGL is on GLX. The hint must be set before glfw.init().
    """
    if os.environ.get("PYOPENGL_PLATFORM", "").lower() not in ("x11", "glx"):
        return
    try:
        glfw.init_hint(glfw.PLATFORM, glfw.PLATFORM_X11)
    except Exception:
        pass        # GLFW older than 3.4 has no platform hint


def verify_context():
    """Fail with a useful message if PyOpenGL cannot see GLFW's context."""
    version = gl.glGetString(gl.GL_VERSION)
    if version is None:
        raise RuntimeError(
            "GLFW created a window but PyOpenGL cannot see its GL context.\n"
            "GLFW and PyOpenGL are on different backends (Wayland/EGL vs\n"
            "X11/GLX). Try: PYOPENGL_PLATFORM=x11 python main.py"
        )
    renderer = gl.glGetString(gl.GL_RENDERER)
    print("OpenGL:", version.decode(), flush=True)
    if renderer:
        print("Renderer:", renderer.decode(), flush=True)


def init_opengl():
    gl.glEnable(gl.GL_DEPTH_TEST)
    gl.glDepthFunc(gl.GL_LEQUAL)
    # Snowflakes are point sprites; core profile needs this to honour gl_PointSize.
    gl.glEnable(gl.GL_PROGRAM_POINT_SIZE)
    # Ground is made of single-sided quads; culling stays off for now.
    gl.glDisable(gl.GL_CULL_FACE)

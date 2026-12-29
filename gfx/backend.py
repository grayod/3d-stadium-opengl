"""Make GLFW and PyOpenGL agree on one GL backend.

The GLFW wheel ships two builds (x11/libglfw.so and wayland/libglfw.so) and
picks one from XDG_SESSION_TYPE. PyOpenGL separately picks GLX or EGL from
PYOPENGL_PLATFORM. On a Wayland session those two can end up on opposite
sides: GLFW creates an EGL context while PyOpenGL asks glXGetCurrentContext()
for it, gets NULL, and every glVertexAttribPointer dies with
"Attempt to retrieve context when no valid context".

This module resolves both from a single decision, so they can never disagree.
It must run before glfw or OpenGL is imported.
"""

import os


def select_backend():
    """Choose X11 (GLX) or Wayland (EGL) and pin both libraries to it."""
    requested = os.environ.get("PYOPENGL_PLATFORM", "").lower()

    if requested in ("x11", "glx"):
        variant = "x11"
    elif requested in ("egl", "wayland"):
        variant = "wayland"
    elif os.environ.get("DISPLAY"):
        variant = "x11"           # X11, or XWayland on a Wayland session
    else:
        variant = "wayland"

    os.environ["PYGLFW_LIBRARY_VARIANT"] = variant
    os.environ["PYOPENGL_PLATFORM"] = "x11" if variant == "x11" else "egl"
    # PyOpenGL wraps every GL call in a glGetError check and array-size test.
    # The scene issues thousands of uniform calls per frame, so those checks
    # cost several milliseconds on a weak CPU. Disable them before OpenGL is
    # first imported (this module is imported for that side effect).
    os.environ.setdefault("PYOPENGL_ERROR_CHECKING", "false")
    os.environ.setdefault("PYOPENGL_ARRAY_SIZE_CHECKING", "false")
    return variant

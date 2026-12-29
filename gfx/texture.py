"""Load images with Pillow and upload them as OpenGL textures."""

import os

import numpy as np
import OpenGL.GL as gl
from PIL import Image

from gfx.paths import texture_path

# Extension tokens, spelled out so no extension module import is required.
GL_TEXTURE_MAX_ANISOTROPY_EXT = 0x84FE
GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT = 0x84FF

# 4x anisotropic filtering keeps ground textures sharp at grazing angles
# without the cost of 8x, which is close to 1.5x slower on weak iGPUs.
MAX_ANISOTROPY = 4.0


def load_texture(path, srgb=False, alpha=False):
    """Upload a jpg/png as a mipmapped, repeating 2D texture.

    `alpha=True` keeps the image's alpha channel (RGBA) instead of dropping it,
    for materials that need transparency.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"missing texture: {path}\n"
                                f"run: python tools/fetch_textures.py")
    return load_image_texture(Image.open(path), srgb=srgb, alpha=alpha)


def load_image_texture(image, srgb=False, alpha=False):
    """Upload a Pillow image as a mipmapped, repeating 2D texture."""
    if alpha:
        image = image.convert("RGBA")
        internal, fmt = (gl.GL_SRGB8_ALPHA8 if srgb else gl.GL_RGBA8), gl.GL_RGBA
    else:
        image = image.convert("RGB")
        internal, fmt = (gl.GL_SRGB8 if srgb else gl.GL_RGB8), gl.GL_RGB
    width, height = image.size
    pixels = image.tobytes()

    texture = gl.glGenTextures(1)
    gl.glBindTexture(gl.GL_TEXTURE_2D, texture)
    gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
    gl.glTexImage2D(
        gl.GL_TEXTURE_2D, 0,
        internal,
        width, height, 0,
        fmt, gl.GL_UNSIGNED_BYTE, pixels,
    )
    gl.glGenerateMipmap(gl.GL_TEXTURE_2D)

    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER,
                       gl.GL_LINEAR_MIPMAP_LINEAR)
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_REPEAT)
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_REPEAT)
    apply_anisotropy()
    return texture


def apply_anisotropy():
    """Sharpen ground textures at grazing angles; silently skip if unsupported."""
    try:
        maximum = float(np.asarray(
            gl.glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT)).ravel()[0])
    except Exception:
        return
    if maximum >= 2.0:
        gl.glTexParameterf(gl.GL_TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY_EXT,
                           min(MAX_ANISOTROPY, maximum))


def make_flat_texture(rgb):
    """1x1 constant texture, for surfaces that need no image."""
    texture = gl.glGenTextures(1)
    gl.glBindTexture(gl.GL_TEXTURE_2D, texture)
    pixels = bytes(int(max(0.0, min(1.0, c)) * 255) for c in rgb)
    gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
    gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGB8, 1, 1, 0,
                    gl.GL_RGB, gl.GL_UNSIGNED_BYTE, pixels)
    gl.glGenerateMipmap(gl.GL_TEXTURE_2D)
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER,
                       gl.GL_LINEAR_MIPMAP_LINEAR)
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_REPEAT)
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_REPEAT)
    return texture


def load_texture_set(name):
    """<name>_color.jpg (sRGB) + <name>_normal.jpg + <name>_rough.jpg (linear).

    Optional <name>_ao.jpg carries ambient occlusion; a missing file means
    "nothing occluded".
    """
    ao_path = texture_path(f"{name}_ao.jpg")
    if os.path.exists(ao_path):
        ao = load_texture(ao_path, srgb=False)
    else:
        ao = make_flat_texture((1.0, 1.0, 1.0))
    return {
        "albedo": load_texture(texture_path(f"{name}_color.jpg"), srgb=True),
        "normal": load_texture(texture_path(f"{name}_normal.jpg"), srgb=False),
        "rough": load_texture(texture_path(f"{name}_rough.jpg"), srgb=False),
        "ao": ao,
    }


def load_gltf_texture_set(gltf_path):
    """Poly Haven glTF material: diff + nor_gl + packed ARM."""
    from gfx.model import load_gltf_mesh

    material = load_gltf_mesh(gltf_path)
    rough_path = material.metallic_roughness or ""
    return {
        "albedo": load_texture(material.base_color, srgb=True),
        "normal": load_texture(material.normal, srgb=False),
        "rough": load_texture(rough_path, srgb=False),
        "ao": load_texture(rough_path, srgb=False),
    }

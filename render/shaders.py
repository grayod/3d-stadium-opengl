"""Load the programs the scene draws with."""

from gfx.paths import shader_path
from gfx.shader import load_program


def load_shaders():
    common = shader_path("common.glsl")
    return {
        # one lit vertex shader is shared by opaque ground and water
        "lit": load_program(shader_path("lit.vert"), shader_path("lit.frag"), common),
        "lit_instanced": load_program(shader_path("lit_instanced.vert"), shader_path("lit.frag"), common),
        "skinned": load_program(shader_path("skinned.vert"), shader_path("lit.frag"), common),
        "net": load_program(shader_path("net.vert"), shader_path("lit.frag"), common),
        "water": load_program(shader_path("lit.vert"), shader_path("water.frag"), common),
        "glass": load_program(shader_path("lit.vert"), shader_path("glass.frag"), common),
        "sky": load_program(shader_path("sky.vert"), shader_path("sky.frag"), common),
        "snow": load_program(shader_path("snow.vert"), shader_path("snow.frag"), common),
        "rain": load_program(shader_path("rain.vert"), shader_path("rain.frag"), common),
        "shadow": load_program(shader_path("shadow.vert"), shader_path("shadow.frag")),
        "shadow_instanced": load_program(shader_path("shadow_instanced.vert"), shader_path("shadow.frag")),
        "hud": load_program(shader_path("hud.vert"), shader_path("hud.frag")),
        # FXAA while stretching the render target to the window
        "upscale": load_program(shader_path("sky.vert"),
                                shader_path("upscale.frag")),
    }

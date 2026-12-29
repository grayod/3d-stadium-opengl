"""Per-frame drawing. The only place in the project that issues draw calls."""

import math

import OpenGL.GL as gl

from gfx import math3d
from gfx.frustum import planes_from_view_projection, sphere_visible
from gfx.mesh import InstancedMesh
from gfx.shadow import sun_shadow_view_proj
from scene import layout
from scene.atmosphere import (apply_atmosphere, apply_glass_atmosphere,
                              flake_color, rain_color)

SNOW_BOX = (56.0, 36.0, 56.0)      # metres around the camera
SNOW_FALL_SPEED = 2.4              # metres per second
SNOW_FLAKE_SIZE = 0.060            # metres across
SNOW_GROUND_MARGIN = 2.0           # keep the box bottom just under the ground

RAIN_BOX = (64.0, 80.0, 64.0)      # taller, so drops are seen above the scene
RAIN_FALL_SPEED = 15.0             # metres per second
RAIN_STREAK = 0.55                 # streak length in metres
RAIN_WIND = 0.10                   # sideways metres per metre fallen
RAIN_GROUND_MARGIN = 3.0
RAIN_CENTRE_DROP = 8.0             # centre sits below the eye, not above it

NET_BULGE_RADIUS = 1.0             # metres around the ball the net moves
NET_BULGE_DEPTH = 0.5              # how far it stretches


def apply_camera_uniforms(program, camera, view_projection):
    program.set_mat4("u_view_proj", view_projection)
    program.set_vec3("u_cam_pos", camera.position)


def apply_surface(program, surface):
    program.set_texture("u_albedo_tex", 0, surface["albedo"])
    program.set_texture("u_normal_tex", 1, surface["normal"])
    program.set_texture("u_rough_tex", 2, surface["rough"])
    program.set_texture("u_ao_tex", 3, surface["ao"])
    program.set_vec3("u_tint", surface["tint"])
    program.set_float("u_specular", surface["specular"])
    program.set_float("u_stripes", surface["stripes"])
    program.set_float("u_stripe_scale", surface["stripe_scale"])
    program.set_float("u_emissive", surface["emissive"])


def apply_shadow(program, shadow):
    """Bind the sun shadow map, or disable shadows."""
    if shadow is None:
        program.set_float("u_shadow_enabled", 0.0)
        return

    shadow_map, light_view_proj = shadow
    program.set_texture("u_shadow_map", 4, shadow_map.texture)
    program.set_mat4("u_light_view_proj", light_view_proj)
    program.set_float("u_shadow_enabled", 1.0)
    program.set_float("u_shadow_bias", 0.0012)
    texel = 1.0 / float(shadow_map.size)
    program.set_float("u_shadow_texel_u", texel)
    program.set_float("u_shadow_texel_v", texel)


def apply_underwater(program, camera, atmosphere):
    """Underwater fog replaces air fog; water is no longer see-through."""
    underwater = camera.position[1] < layout.SEA_LEVEL
    program.set_float("u_underwater", 1.0 if underwater else 0.0)
    if underwater:
        program.set_vec3("u_fog_color", (0.02, 0.07, 0.11))
        program.set_float("u_fog_density", max(atmosphere.palette.fog_density,
                                               0.012))
        program.set_vec3("u_sky_top", (0.01, 0.05, 0.09))
        program.set_vec3("u_sky_horizon", (0.02, 0.09, 0.14))


def apply_glass_surface(program, surface):
    """The glass program uses its own small set of material uniforms."""
    program.set_texture("u_albedo_tex", 0, surface["albedo"])
    program.set_vec3("u_tint", surface["tint"])
    program.set_float("u_opacity", surface["opacity"])
    program.set_float("u_reflect", surface["reflect"])


def render_shadows(program, world, atmosphere, shadow_map,
                   viewport_width, viewport_height, shadow_instanced=None,
                   surfaces=None):
    """Rebuild the sun shadow map, then restore the main framebuffer."""
    light_view_proj = sun_shadow_view_proj(atmosphere)
    if light_view_proj is None:
        return None

    gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, shadow_map.fbo)
    gl.glViewport(0, 0, shadow_map.size, shadow_map.size)
    gl.glClear(gl.GL_DEPTH_BUFFER_BIT)

    for obj in world:
        if obj.kind != "lit" or obj.surface is None:
            continue   # seats are inside a shadowed bowl; they cost no pass
        if not getattr(obj, "visible", True):
            continue
        if surfaces is not None and _is_blended(obj.surface, surfaces):
            continue   # cut-out signs would cast a square shadow
        if obj.name in ("sea floor", "world base", "land apron", "pitch"):
            continue   # ground under the sun cannot shadow the scene
        shadow_program = (shadow_instanced
                          if isinstance(obj.mesh, InstancedMesh)
                          and shadow_instanced is not None else program)
        shadow_program.use()
        shadow_program.set_mat4("u_light_view_proj", light_view_proj)
        shadow_program.set_mat4_data("u_model", obj.model_data)
        obj.mesh.draw()

    gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
    gl.glDrawBuffer(gl.GL_BACK)
    gl.glReadBuffer(gl.GL_BACK)
    gl.glViewport(0, 0, int(viewport_width), int(viewport_height))
    return (shadow_map, light_view_proj)


def draw_sky(program, camera, atmosphere, sky_vao, elapsed):
    """Fullscreen triangle, drawn after the opaque world.

    Depth testing stays on and the sky sits at the far plane, so it only
    shades pixels the world did not cover. Depth writes stay off.
    """
    gl.glDepthMask(gl.GL_FALSE)

    program.use()
    apply_atmosphere(program, atmosphere)
    apply_underwater(program, camera, atmosphere)
    apply_camera_uniforms(program, camera, camera.view_projection())
    program.set_float("u_sky_time", elapsed)
    program.set_vec3("u_cam_forward", camera.forward())
    program.set_vec3("u_cam_right", camera.right())
    program.set_vec3("u_cam_up", camera.up())
    program.set_float("u_tan_half_fov", math.tan(math.radians(camera.fov) * 0.5))
    program.set_float("u_aspect", camera.aspect)

    gl.glBindVertexArray(sky_vao)
    gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3)
    gl.glBindVertexArray(0)

    gl.glDepthMask(gl.GL_TRUE)


def draw_screen(program, target, vao):
    """Stretch the render target to the window through the FXAA shader."""
    gl.glDisable(gl.GL_DEPTH_TEST)
    gl.glDepthMask(gl.GL_FALSE)

    program.use()
    program.set_texture("u_source", 0, target.color)
    program.set_vec2("u_texel", (1.0 / target.size[0], 1.0 / target.size[1]))
    gl.glBindVertexArray(vao)
    gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3)
    gl.glBindVertexArray(0)

    gl.glDepthMask(gl.GL_TRUE)
    gl.glEnable(gl.GL_DEPTH_TEST)


def draw_object(obj, program, camera, surfaces, atmosphere, view_projection, elapsed,
                shadow=None):
    program.use()
    apply_atmosphere(program, atmosphere)
    apply_camera_uniforms(program, camera, view_projection)
    apply_shadow(program, shadow)
    apply_underwater(program, camera, atmosphere)
    program.set_mat4_data("u_model", obj.model_data)
    program.set_mat3_data("u_normal_mat", obj.normal_data)
    program.set_float("u_time", elapsed)
    if obj.surface is not None:
        material = obj.surface if isinstance(obj.surface, dict) else surfaces[obj.surface]
        apply_surface(program, material)
    if obj.tint is not None:
        program.set_vec3("u_tint", obj.tint)
    obj.mesh.draw()


def draw_world(world, camera, shaders, surfaces, atmosphere, elapsed, shadow=None,
               net_ball=None):
    view_projection = camera.view_projection()
    planes = planes_from_view_projection(view_projection)
    underwater = camera.position[1] < layout.SEA_LEVEL

    # Per-program state is identical for every object, so apply it only when
    # the shader actually changes. Only the model, normal matrix and tint
    # remain per object.
    program = None
    material = None
    tint = None

    for obj in world:
        if not getattr(obj, "visible", True):
            continue
        if obj.kind == "glass" or obj.kind == "water":
            continue
        # Blended materials (the sakura canopy) are drawn by draw_foliage.
        if obj.surface is not None and _is_blended(obj.surface, surfaces):
            continue
        # Above the water, the opaque water shader samples sand itself; the
        # hidden sea-floor mesh only needs drawing for underwater views.
        if obj.name == "sea floor" and not underwater:
            continue
        if not sphere_visible(planes, *obj.bounds()):
            continue

        if shaders[obj.kind] is not program:
            program = shaders[obj.kind]
            program.use()
            apply_atmosphere(program, atmosphere)
            apply_camera_uniforms(program, camera, view_projection)
            apply_shadow(program, shadow)
            apply_underwater(program, camera, atmosphere)
            program.set_float("u_time", elapsed)
            material = None
            tint = None

        if obj.surface is not None:
            if isinstance(obj.surface, dict):
                surface = obj.surface
            else:
                surface = surfaces[obj.surface]
            if surface is not material:
                apply_surface(program, surface)
                material = surface
                tint = surface["tint"]
            wanted = obj.tint if obj.tint is not None else surface["tint"]
            if wanted is not tint:
                program.set_vec3("u_tint", wanted)
                tint = wanted

        if obj.kind == "net":
            # The net shader bulges vertices around the ball.
            position = (net_ball.position if net_ball is not None
                        else (0.0, -1000.0, 0.0))
            program.set_vec3("u_ball_pos", position)
            program.set_float("u_ball_radius", NET_BULGE_RADIUS)
            program.set_float("u_ball_bulge", NET_BULGE_DEPTH)

        program.set_mat4_data("u_model", obj.model_data)
        program.set_mat3_data("u_normal_mat", obj.normal_data)
        obj.mesh.draw()


def _surface_dict(surface, surfaces):
    return surface if isinstance(surface, dict) else surfaces[surface]


def _is_blended(surface, surfaces):
    return bool(_surface_dict(surface, surfaces).get("blend"))


def draw_foliage(world, camera, shaders, surfaces, atmosphere, elapsed,
                 shadow=None):
    """Blended world objects (the sakura canopy and crests), after the opaque scene.

    Depth writes are off and the depth test stays on, so leaves are hidden by
    players and stands in front of them but do not hide each other.
    """
    view_projection = camera.view_projection()
    planes = planes_from_view_projection(view_projection)
    program = shaders["lit"]

    gl.glEnable(gl.GL_BLEND)
    gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
    gl.glDepthMask(gl.GL_FALSE)

    for obj in world:
        if obj.kind != "lit" or obj.surface is None:
            continue
        if not _is_blended(obj.surface, surfaces):
            continue
        if not sphere_visible(planes, *obj.bounds()):
            continue
        draw_object(obj, program, camera, surfaces, atmosphere,
                    view_projection, elapsed, shadow)

    gl.glDepthMask(gl.GL_TRUE)
    gl.glDisable(gl.GL_BLEND)


def draw_actors(actors, camera, shaders, atmosphere, elapsed, shadow=None):
    """Skinned characters: one bone palette per actor, shared program."""
    if not actors:
        return
    view_projection = camera.view_projection()
    planes = planes_from_view_projection(view_projection)
    program = shaders["skinned"]
    program.use()
    apply_atmosphere(program, atmosphere)
    apply_camera_uniforms(program, camera, view_projection)
    apply_shadow(program, shadow)
    apply_underwater(program, camera, atmosphere)
    program.set_float("u_time", elapsed)

    for actor in actors:
        if actor.clip is None:
            continue
        # Skinning is the expensive part; skip it entirely off screen.
        centre = (actor.position[0], actor.position[1] + 1.0, actor.position[2])
        if not sphere_visible(planes, centre, 2.0):
            continue
        model = actor.model_matrix()
        program.set_mat4("u_model", model)
        program.set_mat3("u_normal_mat", math3d.normal_matrix(model))
        program.set_mat4_array("u_joints", actor.joint_matrices())
        for mesh, surface in zip(actor.parts, actor.surfaces):
            apply_surface(program, surface)
            mesh.draw()


def draw_ball(ball, camera, shaders, surfaces, atmosphere, elapsed, shadow=None):
    """The football, as one ordinary lit object with a moving model matrix."""
    if ball is None:
        return
    program = shaders["lit"]
    program.use()
    apply_atmosphere(program, atmosphere)
    apply_camera_uniforms(program, camera, camera.view_projection())
    apply_shadow(program, shadow)
    apply_underwater(program, camera, atmosphere)
    program.set_float("u_time", elapsed)
    apply_surface(program, surfaces["ball"])

    model = ball.model_matrix()
    program.set_mat4("u_model", model)
    program.set_mat3("u_normal_mat", math3d.normal_matrix(model))
    ball.mesh.draw()


def draw_water(world, camera, shaders, surfaces, atmosphere, elapsed):
    """Transparent water, drawn after the opaque sea floor and world."""
    view_projection = camera.view_projection()
    planes = planes_from_view_projection(view_projection)
    program = shaders["water"]

    gl.glEnable(gl.GL_BLEND)
    gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
    gl.glDepthMask(gl.GL_FALSE)

    # The water shader reads the same sand texture as the sea floor, so the
    # colour seen through the surface matches the bottom the camera can visit.
    program.use()
    program.set_texture("u_sand_tex", 5, surfaces["sea_floor"]["albedo"])

    for obj in world:
        if obj.kind != "water":
            continue
        if not sphere_visible(planes, *obj.bounds()):
            continue
        draw_object(obj, program, camera, surfaces, atmosphere,
                    view_projection, elapsed, shadow=None)

    gl.glDepthMask(gl.GL_TRUE)
    gl.glDisable(gl.GL_BLEND)


def draw_glass(world, camera, shaders, surfaces, atmosphere, elapsed):
    """Transparent shell, drawn after the opaque world with blending on."""
    program = shaders["glass"]
    view_projection = camera.view_projection()
    planes = planes_from_view_projection(view_projection)

    gl.glEnable(gl.GL_BLEND)
    gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
    gl.glDepthMask(gl.GL_FALSE)

    for obj in world:
        if obj.kind != "glass":
            continue
        if not sphere_visible(planes, *obj.bounds()):
            continue
        program.use()
        apply_glass_atmosphere(program, atmosphere)
        apply_camera_uniforms(program, camera, view_projection)
        program.set_mat4_data("u_model", obj.model_data)
        program.set_mat3_data("u_normal_mat", obj.normal_data)
        program.set_float("u_time", elapsed)
        apply_glass_surface(program, surfaces[obj.surface])
        obj.mesh.draw()

    gl.glDepthMask(gl.GL_TRUE)
    gl.glDisable(gl.GL_BLEND)


def draw_snowfall(program, camera, snowfall, atmosphere, elapsed, viewport_height):
    """Falling flakes. Depth-tested against the world, never depth-written."""
    density = atmosphere.snow
    if density <= 0.002:
        return

    program.use()
    apply_camera_uniforms(program, camera, camera.view_projection())
    apply_atmosphere(program, atmosphere)

    program.set_vec3("u_center", snow_box_center(camera))
    program.set_vec3("u_box", SNOW_BOX)
    program.set_float("u_time", elapsed)
    program.set_float("u_fall_speed", SNOW_FALL_SPEED)
    program.set_float("u_size", SNOW_FLAKE_SIZE)
    program.set_float("u_viewport_height", float(viewport_height))
    program.set_float("u_tan_half_fov", math.tan(math.radians(camera.fov) * 0.5))
    program.set_float("u_density", density)
    program.set_vec3("u_flake_color", flake_color(atmosphere))

    gl.glEnable(gl.GL_BLEND)
    gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
    gl.glDepthMask(gl.GL_FALSE)

    snowfall.draw()

    gl.glDepthMask(gl.GL_TRUE)
    gl.glDisable(gl.GL_BLEND)


def draw_rainfall(program, camera, rainfall, atmosphere, elapsed, viewport_height):
    """Falling streaks. Same depth rules as snow, but thin and grey-blue."""
    density = atmosphere.rain
    if density <= 0.002:
        return

    program.use()
    apply_camera_uniforms(program, camera, camera.view_projection())
    apply_atmosphere(program, atmosphere)

    program.set_vec3("u_center", rain_box_center(camera))
    program.set_vec3("u_box", RAIN_BOX)
    program.set_float("u_time", elapsed)
    program.set_float("u_fall_speed", RAIN_FALL_SPEED)
    program.set_float("u_size", RAIN_STREAK)
    program.set_float("u_viewport_height", float(viewport_height))
    program.set_float("u_tan_half_fov", math.tan(math.radians(camera.fov) * 0.5))
    program.set_float("u_density", density)
    program.set_float("u_wind", RAIN_WIND)
    program.set_float("u_slant", RAIN_WIND)
    program.set_vec3("u_drop_color", rain_color(atmosphere))

    gl.glEnable(gl.GL_BLEND)
    gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
    gl.glDepthMask(gl.GL_FALSE)

    rainfall.draw()

    gl.glDepthMask(gl.GL_TRUE)
    gl.glDisable(gl.GL_BLEND)


def snow_box_center(camera):
    """Follow the camera, but never put the box's bottom below the ground."""
    lowest_center = SNOW_BOX[1] * 0.5 - SNOW_GROUND_MARGIN
    return (camera.position[0],
            max(camera.position[1], lowest_center),
            camera.position[2])


def rain_box_center(camera):
    """Sit the rain box below the eye so drops fall through the view.

    Without the drop the box is centred on the camera, which puts most drops
    overhead and almost none in front of the ground.
    """
    lowest_center = RAIN_BOX[1] * 0.5 - RAIN_GROUND_MARGIN
    return (camera.position[0],
            max(camera.position[1] - RAIN_CENTRE_DROP, lowest_center),
            camera.position[2])

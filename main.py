#!/usr/bin/env python3
"""
Stadium by the sea — OpenGL 3.3 core, GLFW + PyOpenGL.

Current step: a stadium standing on its own pier in the sea, wrapped in a
twisted glass shell, reached by a footbridge from the waterfront — a continuous
rounded bowl of 21,000 seats, floodlights, goals, and a running day/night clock.

Controls
    W A S D            move forward / left / back / right
    arrow keys         turn the view (head look)
    drag left mouse    turn the view too
    Q / E              down / up
    Shift              faster      Ctrl  slower
    [ / ]              render scale down / up (quality)
    A                  move left
    F                  antialiasing (FXAA) on or off
    M                  jump to the match view on the pitch
    C                  cinematic camera tour on or off
    \\                  cinematic speed 1x -> 2x -> 3x -> 4x -> 1x
    T                  time speed 1x -> 2x -> 4x -> 6x -> 8x -> 1x
    1                  snow on or off
    2                  rain on or off
    0                  clear weather
    5 6 7 8            jump to morning / afternoon / sunset / night
    L                  sun shadows on or off
    Esc                quit

Collision keeps the camera out of the ground, walls, stands, roof and props.

Run:  python main.py
"""

from gfx.backend import select_backend

# Must happen before glfw / OpenGL are imported: both read their backend choice
# from the environment at import time.
select_backend()

import glfw                         # noqa: E402
import OpenGL.GL as gl              # noqa: E402

from gfx.camera import (MAX_DELTA, create_camera, update_camera,
                        update_viewport)
from gfx.mesh import create_empty_vao
from gfx.particles import make_rainfall, make_snowfall
from gfx.rendertarget import RenderTarget
from gfx.shadow import ShadowMap
from gfx.window import create_window, init_opengl
from render.draw import (draw_actors, draw_ball, draw_foliage, draw_glass,
                         draw_rainfall, draw_screen, draw_sky, draw_snowfall,
                         draw_water, draw_world, render_shadows)
from render.hud import create_hud
from render.shaders import load_shaders
from scene.cinematic import Cinematic
from scene.collision import build_collision_world
from scene.match import build_match
from scene.surfaces import load_surfaces
from scene.timeofday import (clock_caption, create_clock, current_atmosphere,
                             pressed_once, update_clock)
from scene.world import build_world

# Render-scale presets, cycled with [ and ]. The HUD stays at full resolution.
QUALITY_PRESETS = (("low", 0.50), ("medium", 0.67), ("high", 0.75),
                   ("native", 1.0))
DEFAULT_QUALITY = 1

# The shadow map only depends on the sun, so rebuilding it every other frame
# is invisible and halves its cost when shadows are on.
SHADOW_UPDATE_FRAMES = 2

# Longest animation/physics step accepted after a stall (tab switch, hitch).
MAX_MATCH_DELTA = 0.5

# Weather particles are blended over the whole screen; these counts are the
# compromise between a believable flurry and the UHD 600's fill rate.
SNOWFLAKES = 6000
RAINDROPS = 9000


def run_main_loop(window, shaders, surfaces, world, camera, sky_vao, clock,
                  hud, snowfall, rainfall, collision, shadow_map, target,
                  cinematic, match=None):
    previous = glfw.get_time()
    elapsed = 0.0
    fps = 0.0
    fps_frames = 0
    fps_time = 0.0
    # Shadows are correct, but rebuilding a 1024 map every frame is a big
    # cost on weak GPUs. Start with them off; L turns them on when wanted.
    shadows = False
    shadow = None
    shadow_age = 0
    quality = DEFAULT_QUALITY
    antialias = True

    while not glfw.window_should_close(window):
        # Poll first so input is current for this frame, not one frame late.
        glfw.poll_events()

        current = glfw.get_time()
        raw_delta = max(0.0, current - previous)
        # Clamp frame spikes once, for movement, clock and particles alike.
        delta = min(raw_delta, MAX_DELTA)
        previous = current
        elapsed += delta

        # Frame rate readout, refreshed twice a second so the caption buffer
        # is not re-uploaded on every frame.
        fps_frames += 1
        fps_time += raw_delta
        if fps_time >= 0.5:
            fps = fps_frames / fps_time
            fps_frames = 0
            fps_time = 0.0

        if pressed_once(clock, window, glfw.KEY_C):
            cinematic.toggle(camera)
            print(f"cinematic: {'on' if cinematic.active else 'off'}", flush=True)
        if pressed_once(clock, window, glfw.KEY_BACKSLASH):
            cinematic.cycle_speed()
        if cinematic.active:
            # The tour drives the camera; Esc must still quit.
            if glfw.get_key(window, glfw.KEY_ESCAPE) == glfw.PRESS:
                glfw.set_window_should_close(window, True)
            cinematic.update(delta, camera)
        else:
            update_camera(camera, window, delta, collision)
        update_clock(clock, window, delta)
        atmosphere = current_atmosphere(clock)
        if match is not None:
            # Animation and ball physics must follow the real frame time.
            # `delta` is clamped for movement; at low fps that made the clips
            # play in slow motion. Cap only to survive a long stall.
            match.update(min(raw_delta, MAX_MATCH_DELTA))

        if pressed_once(clock, window, glfw.KEY_LEFT_BRACKET):
            quality = max(0, quality - 1)
        if pressed_once(clock, window, glfw.KEY_RIGHT_BRACKET):
            quality = min(len(QUALITY_PRESETS) - 1, quality + 1)
        quality_name, render_scale = QUALITY_PRESETS[quality]

        if pressed_once(clock, window, glfw.KEY_F):
            antialias = not antialias
            print(f"antialiasing: {'on' if antialias else 'off'}", flush=True)

        if pressed_once(clock, window, glfw.KEY_M):
            # Pitch-side view of the animated match, so it is reachable
            # without walking all the way in.
            camera.position[:] = (-6.0, 3.0, 12.0)
            camera.yaw = 170.0
            camera.pitch = -4.0
            camera.velocity[:] = 0.0
            camera.invalidate_view_projection()

        width, height = glfw.get_framebuffer_size(window)
        if width <= 0 or height <= 0:
            glfw.swap_buffers(window)
            continue

        # Draw the world into a smaller target, then stretch it to the window.
        render_width = max(1, int(round(width * render_scale)))
        render_height = max(1, int(round(height * render_scale)))
        target.bind(render_width, render_height)
        gl.glViewport(0, 0, render_width, render_height)
        update_viewport(camera, render_width, render_height)

        gl.glClearColor(0.62, 0.70, 0.80, 1.0)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)

        if pressed_once(clock, window, glfw.KEY_L):
            shadows = not shadows
            print(f"sun shadows: {'on' if shadows else 'off'}", flush=True)

        if shadows:
            if shadow is None or shadow_age <= 0:
                shadow = render_shadows(shaders["shadow"], world, atmosphere,
                                        shadow_map, render_width, render_height,
                                        shaders["shadow_instanced"],
                                        surfaces=surfaces)
                shadow_age = SHADOW_UPDATE_FRAMES
            shadow_age -= 1
            # render_shadows leaves the default framebuffer bound; go back to
            # the scaled target before drawing the scene.
            target.bind(render_width, render_height)
            gl.glViewport(0, 0, render_width, render_height)
        else:
            shadow = None
            shadow_age = 0

        draw_world(world, camera, shaders, surfaces, atmosphere, elapsed, shadow,
                   net_ball=match.ball if match is not None else None)
        if match is not None:
            draw_actors(match.actors, camera, shaders, atmosphere, elapsed, shadow)
            draw_ball(match.ball, camera, shaders, surfaces, atmosphere,
                      elapsed, shadow)
        # Sky last (depth-tested) so it only shades pixels nothing else covered.
        draw_sky(shaders["sky"], camera, atmosphere, sky_vao, elapsed)
        # Blended foliage goes after the sky: it writes no depth, so the sky
        # must not be painted over it.
        draw_foliage(world, camera, shaders, surfaces, atmosphere, elapsed,
                     shadow)
        draw_water(world, camera, shaders, surfaces, atmosphere, elapsed)
        draw_glass(world, camera, shaders, surfaces, atmosphere, elapsed)
        draw_snowfall(shaders["snow"], camera, snowfall, atmosphere,
                      elapsed, render_height)
        draw_rainfall(shaders["rain"], camera, rainfall, atmosphere,
                      elapsed, render_height)

        # Upscale the world, then draw the HUD at the real window resolution.
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
        gl.glViewport(0, 0, width, height)
        if antialias:
            draw_screen(shaders["upscale"], target, sky_vao)
        else:
            target.blit_to_screen(width, height)
        caption = clock_caption(clock)
        if cinematic.active:
            caption = f"CINEMATIC  {caption}"
        if render_scale < 1.0:
            caption = f"{caption}  {quality_name}"
        hud.draw(caption, width, height, fps if fps > 0 else None)

        glfw.swap_buffers(window)


def main():
    window = create_window()
    init_opengl()

    shaders = load_shaders()
    surfaces = load_surfaces()
    world = build_world()
    camera = create_camera()
    sky_vao = create_empty_vao()
    clock = create_clock()
    hud = create_hud(shaders["hud"])
    snowfall = make_snowfall(SNOWFLAKES)
    rainfall = make_rainfall(RAINDROPS)
    collision = build_collision_world()
    shadow_map = ShadowMap(1024)
    target = RenderTarget()
    cinematic = Cinematic()
    match = build_match()

    run_main_loop(window, shaders, surfaces, world, camera, sky_vao, clock, hud,
                  snowfall, rainfall, collision, shadow_map, target, cinematic,
                  match)

    glfw.destroy_window(window)
    glfw.terminate()


if __name__ == "__main__":
    main()

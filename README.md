# Stadium by the Sea

| Overview | From the water |
|:--:|:--:|
| ![Overview of the stadium island](screenshots/01-overview.png) | ![Stadium seen from the sea](screenshots/02-stadium-from-sea.png) |

A real-time 3D football stadium standing on its own pier in the sea, built from
scratch with Python, OpenGL 3.3 and GLFW — no game engine. Fly around a
glass-wrapped stadium with a full pitch, stands, floodlights and nearby cherry
trees; change the time of day, weather and shadows; or jump straight to the
animated match on the pitch.

## Run it

Needs **Python 3.10+** and a graphics driver that supports **OpenGL 3.3**.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

On a Wayland session where the window fails to start, force X11 with:

```bash
PYOPENGL_PLATFORM=x11 python main.py
```

## Controls

| Input | Action |
| --- | --- |
| `W` `A` `S` `D` | Move forward / left / back / right |
| Arrow keys or drag left mouse | Look around |
| `Q` / `E` | Move down / up |
| `Shift` / `Ctrl` | Move faster / slower |
| `C` | Cinematic camera tour on or off |
| `\` | Cinematic speed 1× → 2× → 3× → 4× → 1× |
| `M` | Jump to the match view on the pitch |
| `T` | Time of day speed 1× → 2× → 4× → 6× → 8× → 1× |
| `5` `6` `7` `8` | Jump to morning / afternoon / sunset / night |
| `1` / `2` / `0` | Snow / rain / clear weather |
| `L` | Sun shadows on or off |
| `[` / `]` | Lower / raise render resolution (quality) |
| `F` | Edge smoothing (FXAA) on or off |
| `Esc` | Quit |

Collision keeps the camera out of the ground, walls, stands, roof and props.

## Screenshots

| Daytime | Sunset |
|:--:|:--:|
| ![Sunny afternoon by the sea](screenshots/03-daytime.png) | ![Sunset over the water](screenshots/04-sunset.png) |
| *Sunny afternoon over the glass bowl and water.* | *Sunset over the sea.* |

| Night with aurora | Snow |
|:--:|:--:|
| ![Night sky with aurora over the stadium](screenshots/05-night-aurora.png) | ![Snow falling over the stadium](screenshots/06-snow.png) |
| *Aurora and floodlights at night.* | *Snow settling on roofs and stands.* |

| Rain | Match view |
|:--:|:--:|
| ![Rain falling over the stadium](screenshots/07-rain.png) | ![Animated match on the pitch](screenshots/08-match.png) |
| *Rain and wet surfaces.* | *The animated penalty-box scene on the pitch.* |

| Match action | Match at night |
|:--:|:--:|
| ![Players contesting the ball near the goal](screenshots/09-match-action.png) | ![Night match under floodlights](screenshots/10-match-night.png) |
| *Players contesting the ball in front of the goal.* | *The match under the floodlights.* |

## What is in the repository

- `main.py` — starts the window and runs the frame loop.
- `scene/` — builds the world, animation, weather, time of day and collision.
- `render/` — draw passes, shadow pass, HUD and shader loading.
- `gfx/` — OpenGL helpers: camera, meshes, textures, shaders, shadow map.
- `assets/` — GLSL shaders, textures and glTF models.
- `tools/` — offline scripts used to prepare imported assets.
- `screenshots/` — images shown in this README.

## Credits

- Surface textures from ambientCG and Poly Haven (CC0).
- "Sakura Tree 01 - Low Poly Model" by Jogoss (Sketchfab, CC-BY-4.0) — see
  `assets/models/sakura_tree/LICENSE.txt`.
- "Manchester United" crest by Suraj-456tyu (Sketchfab, CC-BY-4.0) — see
  `assets/models/manchester_united/license.txt`.
- Other third-party models have their license files inside their folders under
  `assets/models/`.

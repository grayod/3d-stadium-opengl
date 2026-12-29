"""The animated Mixamo characters: clip playback and placement.

A character is one skinned base mesh plus a library of clips (see
tools/prepare_mixamo.py). Actors are dynamic, so they never enter the static
batch pass; the match module decides which clip each actor plays.
"""

import math
import os

import numpy as np

from gfx import math3d
from gfx.mesh import SkinnedMesh
from gfx.paths import asset_path
from gfx.skinned import joint_matrices, load_character
from scene.surfaces import character_surface

CHARACTER_SCALE = 0.01        # Mixamo exports are in centimetres


class Actor:
    """One character instance with a current clip and playback time."""

    def __init__(self, model, parts, surfaces, position, yaw=0.0):
        self.model = model
        self.parts = parts
        self.surfaces = surfaces
        self.position = np.asarray(position, dtype=np.float64)
        self.yaw = float(yaw)
        self.clip = None
        self.time = 0.0
        self.loop = True
        self.finished = False

    def play(self, name, loop=True):
        """Switch clip by name; returns False when the clip is missing."""
        clip = self.model.clips.get(name)
        if clip is None:
            return False
        self.clip = clip
        self.time = 0.0
        self.loop = loop
        self.finished = False
        return True

    def update(self, delta):
        if self.clip is None:
            return
        self.time += delta
        duration = self.clip.duration
        if duration <= 1e-6:
            self.time = 0.0
        elif self.time >= duration:
            if self.loop:
                self.time %= duration
            else:
                self.time = duration
                self.finished = True

    def joint_matrices(self):
        return joint_matrices(self.model, self.clip, self.time)

    def model_matrix(self):
        facing = math.degrees(math.atan2(self.model.forward[0],
                                        self.model.forward[2]))
        return (math3d.translation(*self.position)
                @ math3d.rotation_y(self.yaw - facing)
                @ math3d.scaling(CHARACTER_SCALE, CHARACTER_SCALE,
                                 CHARACTER_SCALE))


def load_actor(name, position, yaw=0.0):
    """Build one character from assets/models/players/<name>, or None."""
    directory = asset_path("models", "players", name)
    if not os.path.isdir(directory):
        return None

    model = load_character(directory)
    parts = []
    surfaces = []
    for part in model.parts:
        parts.append(SkinnedMesh(part.vertices, part.indices,
                                 part.joints, part.weights))
        surfaces.append(character_surface(part.albedo, part.normal))
    return Actor(model, parts, surfaces, position, yaw)

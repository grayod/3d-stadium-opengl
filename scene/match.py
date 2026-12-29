"""The penalty-box vignette: Maria passes, the player shoots, then reacts.

Maria stands to the side and either plays an air pass or leaves the ball on
the ground. The player responds with a header, scissor kick, penalty or chip,
the ball flies at the goal, and the result picks a celebration or defeat.
Maria then lies down and changes pose every so often.
"""

import math
import random

import numpy as np

from scene import layout
from scene.actors import load_actor
from scene.ball import GROUND, RADIUS, Ball

GOAL_Z = layout.PITCH_HALF_LENGTH
GOAL_HALF = layout.GOAL_WIDTH * 0.5
GOAL_HEIGHT = layout.GOAL_HEIGHT

PLAYER_SPOT = (0.0, layout.Y_PITCH, 38.0)
MARIA_SPOT = (-17.0, layout.Y_PITCH, 28.0)

PASS_CHANCE = 0.55
PASS_RELEASE = 0.55            # seconds into the pass clip
GROUND_KICK_DELAY = 0.7
JOG_SPEED = 3.0
SCORE_CHANCE = 0.62
CELEBRATION_SECONDS = 6.0
DEFEAT_SECONDS = 5.0
LAY_MIN, LAY_MAX = 10.0, 20.0
LAY_LIFT = 0.12               # laying poses sink a few cm into the pitch

# Measured from the foot/head joint motion in each clip: the moment the
# striking limb actually passes the ball (max forward speed at ball height).
STRIKE_FRACTION = {"header": 0.48, "scissor_kick": 0.27,
                   "penalty_kick": 0.51, "chip": 0.30}
DANCES = ("dance_gangnam", "dance_macarena", "dance_1990",
          "dance_freezes", "dance_footwork")
LAY_POSES = ("lay_a", "lay_b", "lay_c")


class Match:
    def __init__(self, maria, player, ball):
        self.maria = maria
        self.player = player
        self.ball = ball
        self.actors = (maria, player)
        self.random = random.Random()
        self.phase = "idle"
        self.timer = 0.0
        self.maria_timer = 0.0
        self.maria_busy = False
        self.pass_released = False
        self.strike_done = False
        self.strike_time = 0.0
        self.scored = False
        self.crossed = False
        self.last_clip = None
        self.ball_previous_z = ball.position[2]
        self.start_round()

    # ------------------------------------------------------------ rounds
    def start_round(self):
        self.timer = 0.0
        self.scored = False
        self.crossed = False
        self.strike_done = False

        self.player.position[:] = PLAYER_SPOT
        self.player.yaw = 0.0
        self.player.play("idle")

        self.maria.position[:] = MARIA_SPOT
        self.maria.yaw = _facing(self.maria.position, self.player.position)

        if self.random.random() < PASS_CHANCE:
            self.phase = "pass"
            self.maria.play("pass", loop=False)
            self.maria_busy = True
            self.pass_released = False
            self.ball.place(MARIA_SPOT + np.array([0.0, 1.1, 0.0]))
        else:
            self.phase = "ground"
            self._play_lay()
            self.maria_busy = False
            self.maria_timer = self.random.uniform(LAY_MIN, LAY_MAX)
            self.ball.place(self.player.position
                            + np.array([-0.2, GROUND - layout.Y_PITCH, 0.5]))
        self.ball_previous_z = self.ball.position[2]

    def update(self, delta):
        # Substep the actors and ball so a slow frame still advances in real
        # time without tunnelling the ball through the goal or the ground.
        steps = max(1, int(math.ceil(delta / 0.033)))
        step = delta / steps
        for _ in range(steps):
            for actor in self.actors:
                actor.update(step)
            self.ball.update(step)

        if self.maria_busy and self.maria.finished:
            self.maria_busy = False
            self._play_lay()
            self.maria_timer = self.random.uniform(LAY_MIN, LAY_MAX)
        self.timer += delta

        handler = getattr(self, f"_phase_{self.phase}", None)
        if handler is not None:
            handler(delta)

        self._check_goal()

        self.maria_timer -= delta
        if not self.maria_busy and self.maria_timer <= 0.0:
            self._play_lay()
            self.maria_timer = self.random.uniform(LAY_MIN, LAY_MAX)

    # ------------------------------------------------------------ phases
    def _phase_pass(self, delta):
        if self.pass_released or self.timer < PASS_RELEASE:
            return

        # Choose the reply first, then make the pass take exactly as long as
        # that clip's strike, so the ball arrives at the player when he hits it.
        clip = self.random.choice(("header", "scissor_kick"))
        self._begin_clip(clip)
        # Slightly above the contact height: the strike is detected a frame
        # after the exact time, by which point the ball is already dropping.
        height = 1.72 if clip == "header" else 1.28
        origin = self.maria.position + np.array([0.0, 1.15, 0.0])
        target = self.player.position + np.array([0.0, height, 0.0])
        self.ball.place(origin)
        self.ball.launch(target, self.strike_time)
        self.ball_previous_z = self.ball.position[2]
        self.pass_released = True

    def _phase_ground(self, delta):
        if self.timer >= GROUND_KICK_DELAY:
            offset = self.ball.position - self.player.position
            if np.linalg.norm(offset[[0, 2]]) > 2.6:
                self.player.play("jog", loop=True)
                self.phase = "jog"
            else:
                self._begin_kick()

    def _phase_jog(self, delta):
        toward = self.ball.position - self.player.position
        toward[1] = 0.0
        distance = float(np.linalg.norm(toward))
        if distance > 1e-6:
            self.player.yaw = math.degrees(math.atan2(toward[0], toward[2]))
            step = min(JOG_SPEED * delta, max(0.0, distance - 0.7))
            self.player.position += toward / distance * step
        if distance <= 0.8 or self.player.finished:
            self._begin_kick()

    def _phase_strike(self, delta):
        if not self.strike_done and self.player.time >= self.strike_time:
            self._shoot()
            self.strike_done = True
        # Do not wait out the whole kick recovery before reacting: the result
        # is already known about a second after contact.
        if (self.player.finished
                or (self.strike_done and self.timer >= self.strike_time + 0.9)):
            self.phase = "result"
            self.timer = 0.0

    def _phase_result(self, delta):
        # React as soon as the result is clear: the ball has crossed the goal
        # line (goal or miss), with a short beat for the net to catch it.
        if not self.crossed and self.timer < 1.5:
            return
        if self.timer < 0.25:
            return
        self.timer = 0.0
        self.player.yaw = 0.0
        self._maria_react()
        if self.scored:
            self.player.play(self.random.choice(DANCES), loop=True)
            self.phase = "celebrate"
        else:
            self.player.play("defeat", loop=False)
            self.phase = "defeat"

    def _maria_react(self):
        """A spectacular scissor-kick goal gets applause, anything else a sigh."""
        if self.scored and self.last_clip == "scissor_kick":
            reaction = "clap"
        else:
            reaction = "disappointed"
        self.maria.position[1] = layout.Y_PITCH
        self.maria.play(reaction, loop=False)
        self.maria_busy = True

    def _phase_celebrate(self, delta):
        if self.timer > CELEBRATION_SECONDS or self.player.finished:
            self.start_round()

    def _phase_defeat(self, delta):
        if self.timer > DEFEAT_SECONDS or self.player.finished:
            self.start_round()

    # ------------------------------------------------------------ actions
    def _begin_kick(self):
        self._begin_clip(self.random.choice(("penalty_kick", "chip")))

    def _begin_clip(self, clip):
        self.player.play(clip, loop=False)
        self.last_clip = clip
        # A scissor kick is hit with the back to the goal, over the head.
        self.player.yaw = 180.0 if clip == "scissor_kick" else 0.0
        self.phase = "strike"
        self.timer = 0.0
        self.strike_done = False
        self.strike_time = self.player.clip.duration * STRIKE_FRACTION[clip]

    def _shoot(self):
        if self.random.random() < SCORE_CHANCE:
            target = np.array([self.random.uniform(-2.7, 2.7),
                               self.random.uniform(0.4, 2.0),
                               GOAL_Z])
        else:
            target = np.array([self.random.choice((-1.0, 1.0))
                               * self.random.uniform(4.3, 6.5),
                               self.random.uniform(0.4, 2.6),
                               GOAL_Z])
        distance = float(np.linalg.norm(target - self.ball.position))
        flight = float(np.clip(distance / 16.0, 0.55, 1.25))
        self.crossed = False
        self.ball.launch(target, flight)

    def _check_goal(self):
        z = self.ball.position[2]
        if self.ball_previous_z < GOAL_Z <= z:
            self.crossed = True
            x, y = self.ball.position[0], self.ball.position[1]
            if (abs(x) <= GOAL_HALF - RADIUS
                    and RADIUS <= y <= GOAL_HEIGHT - RADIUS):
                self.scored = True
        self.ball_previous_z = z

    def _random_lay(self):
        return self.random.choice(LAY_POSES)

    def _play_lay(self):
        self.maria.play(self._random_lay())
        self.maria.position[1] = layout.Y_PITCH + LAY_LIFT


def build_match():
    """Create both characters and the ball, or None when assets are absent."""
    maria = load_actor("maria", MARIA_SPOT, 0.0)
    player = load_actor("player", PLAYER_SPOT, 0.0)
    if maria is None or player is None:
        return None
    return Match(maria, player, Ball())


def _facing(origin, target):
    dx = target[0] - origin[0]
    dz = target[2] - origin[2]
    return math.degrees(math.atan2(dx, dz))

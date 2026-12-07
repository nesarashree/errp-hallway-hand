"""
The hallway machine acting through the MuJoCo model of the PSYONIC Ability Hand.

Each tile is a grip level: tile k = 25k % (0 = open, 4 = closed), so LEFT / STAY / RIGHT
means open more / hold / close more. Closed loop, one step at a time:
    1. the machine picks an action from its belief (Thompson sampling or QMDP)
    2. the grip level clip(s + a) is sent to the hand with the PSYONIC API's set_position()
    3. the hand gets `settle` seconds of simulated time
    4. the mean finger (MCP) angle is read back and rounded to the nearest grip level:
       that level is the machine's new tile s'
    5. the simulated person signals error / ok and the machine updates its belief
Where the machine ends up comes from the hand's physics (e.g. a bar blocking the fingers),
not from the hallway's slip model.

The PSYONIC API and hand model are vendored in third_party/psyonic (MIT licence).
"""

import math
import os
import sys

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PSYONIC = os.path.join(ROOT, "third_party", "psyonic")
sys.path.insert(0, ROOT)
sys.path.insert(0, PSYONIC)

from ah_wrapper import AHSerialClient  # noqa: E402
from ah_simulators.ah_mujoco import Controller  # noqa: E402

from hallway import belief as bl, model  # noqa: E402
from hallway.policies import Planner  # noqa: E402

SCENES = {"free": os.path.join(PSYONIC, "mujoco_xml", "scene.xml"),
          "bar": os.path.join(PSYONIC, "mujoco_xml", "scene_grasp.xml")}

# joint angles in degrees (API limits: fingers 0..100, thumb rotator 0..-100)
FINGER_OPEN, FINGER_CLOSED = 5.0, 90.0
THUMB_FLEX_OPEN, THUMB_FLEX_CLOSED = 5.0, 70.0
THUMB_ROTATOR = -60.0  # fixed, thumb turned in to oppose the fingers
FINGER_ACTUATORS = ["index_mcp_actuator", "middle_mcp_actuator", "ring_mcp_actuator", "pinky_mcp_actuator"]


def grip_percent(tile):
    return 100.0 * tile / (model.N_STATES - 1)


def grip_to_positions(tile):
    """tile 0..4 -> [index, middle, ring, pinky, thumb flexor, thumb rotator] in degrees."""
    f = tile / (model.N_STATES - 1)
    finger = FINGER_OPEN + f * (FINGER_CLOSED - FINGER_OPEN)
    thumb = THUMB_FLEX_OPEN + f * (THUMB_FLEX_CLOSED - THUMB_FLEX_OPEN)
    return [finger, finger, finger, finger, thumb, THUMB_ROTATOR]


def angle_to_tile(finger_angle):
    """Mean finger angle -> nearest grip level (inverse of grip_to_positions)."""
    f = (finger_angle - FINGER_OPEN) / (FINGER_CLOSED - FINGER_OPEN)
    return int(min(model.STATES, key=lambda k: abs(k / (model.N_STATES - 1) - f)))


# Grip readouts. "angle": nearest level to the mean finger angle (fails when an object stops
# the fingers). "force": the same, but a touch force above FULL_GRIP_FORCE counts as 100% grip.
# Measured on the bar: 2.2 N at 50%, 16 N at 75%, 67-73 N when 100% is commanded, so 35 N
# (about the geometric mean of 16 and 73) separates "holding at 75%" from "squeezing at 100%".
FULL_GRIP_FORCE = 35.0


def read_level(finger_angle, touch_force, readout="angle"):
    level = angle_to_tile(finger_angle)
    if readout == "force" and touch_force > FULL_GRIP_FORCE:
        level = model.N_STATES - 1
    return level


def disable_hand_self_collision(m, hand_root="ability_hand"):
    """
    The hand's simplified collision meshes overlap, so with self-contact the fingers jam on the
    palm and never reach their targets. Turn off hand-vs-hand contacts only: hand geoms get
    contype 2 / conaffinity 4, movable objects get both bits, so hand-vs-object contacts remain.
    """
    root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, hand_root)
    for g in range(m.ngeom):
        if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            continue  # visual-only geom
        body, in_hand = m.geom_bodyid[g], False
        while body > 0:
            if body == root:
                in_hand = True
                break
            body = m.body_parentid[body]
        if in_hand:
            m.geom_contype[g], m.geom_conaffinity[g] = 2, 4
        elif m.geom_bodyid[g] != 0:
            m.geom_contype[g] |= 4
            m.geom_conaffinity[g] |= 2


class HandSim:
    """The scene, the Ability Hand controller, and the simulated API client that commands it."""

    def __init__(self, scene="free"):
        self.client = AHSerialClient(simulated=True, write_thread=False)
        self.model = mujoco.MjModel.from_xml_path(SCENES.get(scene, scene))
        disable_hand_self_collision(self.model)
        self.data = mujoco.MjData(self.model)
        self.controller = Controller(hand=self.client.hand, model=self.model)
        self.finger_qpos = [
            self.model.jnt_qposadr[self.model.actuator_trnid[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)][0]]
            for n in FINGER_ACTUATORS]

    def command_grip(self, tile):
        self.client.set_position(positions=grip_to_positions(tile), reply_mode=2)
        self.client.send_command()

    def finger_angle(self):
        return sum(math.degrees(self.data.qpos[a]) for a in self.finger_qpos) / len(self.finger_qpos)

    def touch_force(self):
        """Total normal force (N) on the hand's 30 simulated touch sensors."""
        return float(sum(self.data.sensordata[:self.model.nsensor]))

    def step(self):
        self.controller.actuate(data=self.data)
        mujoco.mj_step(self.model, self.data)

    def run_for(self, seconds, tick=None):
        end = self.data.time + seconds
        while self.data.time < end:
            self.step()
            if tick is not None:
                tick()

    def close(self):
        try:
            self.client.close()
        except ZeroDivisionError:  # its stats printout divides by run time
            pass


class ClosedLoopGame:
    """The hallway game, one step at a time, with the hand deciding where the machine lands."""

    def __init__(self, goal, T=20, eps=0.05, method="thompson", start=0, seed=1, readout="angle"):
        self.goal, self.T, self.eps, self.method, self.readout = goal, T, eps, method, readout
        self.rng = np.random.default_rng(seed)
        P = model.nominal_dynamics()
        self.person_best = model.best_mask(model.solve(P, T)[0])
        self.planner = Planner(P, T, self.person_best, eps)
        self.belief = np.full(model.N_STATES, 1.0 / model.N_STATES)
        self.beliefs, self.tiles, self.steps = [self.belief.copy()], [start], []

    def choose(self):
        t, s = len(self.steps), self.tiles[-1]
        ai = self.planner.act(self.method, self.belief, t, s, self.rng)
        return ai, model.clamp(s + model.ACTIONS[ai])

    def observe(self, ai, finger_angle, touch_force=0.0):
        t, s = len(self.steps), self.tiles[-1]
        landed = read_level(finger_angle, touch_force, self.readout)
        error = bl.person_error(self.person_best, self.goal, t, s, ai, self.eps, self.rng.random())
        self.belief = bl.update(self.belief, self.person_best, t, s, ai, error, self.eps)
        self.steps.append({"t": t, "tile": s, "action": model.ACTIONS[ai], "landed": landed,
                           "error": bool(error), "finger_angle": finger_angle,
                           "touch_force": touch_force})
        self.beliefs.append(self.belief.copy())
        self.tiles.append(landed)


def play(sim, game, settle=0.5, hold=0.5, tick=None, on_step=None):
    """Run the closed loop. on_step(k) is called once step k is known (k = 0 is the start)."""
    sim.command_grip(game.tiles[0])
    sim.run_for(settle, tick)
    if on_step:
        on_step(0)
    sim.run_for(hold, tick)
    for k in range(1, game.T + 1):
        ai, target = game.choose()
        sim.command_grip(target)
        sim.run_for(settle, tick)
        game.observe(ai, sim.finger_angle(), sim.touch_force())
        if on_step:
            on_step(k)
        sim.run_for(hold if k < game.T else max(hold, 1.5), tick)

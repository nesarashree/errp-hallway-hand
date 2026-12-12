"""hallway machine driving the MuJoCo model of the PSYONIC Ability Hand.
tiles are grip levels (tile k = 25k%, 0 open, 4 closed) so LEFT/STAY/RIGHT = open more/hold/close more.
each step: pick action from belief, send clip(s + a) via set_position(), let it settle, read mean
finger angle back as the new tile, person signals error/ok, update belief. so where it lands comes
from the physics (e.g. bar blocking fingers), not the slip model. PSYONIC api + model in third_party/psyonic (MIT).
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

# joint angles in deg (api limits: fingers 0..100, thumb rotator 0..-100)
FINGER_OPEN, FINGER_CLOSED = 5.0, 90.0
THUMB_FLEX_OPEN, THUMB_FLEX_CLOSED = 5.0, 70.0
THUMB_ROTATOR = -60.0  # fixed, thumb turned in to oppose fingers
FINGER_ACTUATORS = ["index_mcp_actuator", "middle_mcp_actuator", "ring_mcp_actuator", "pinky_mcp_actuator"]


def grip_percent(tile):
    return 100.0 * tile / (model.N_STATES - 1)


def grip_to_positions(tile):
    """tile 0..4 -> [index, middle, ring, pinky, thumb flexor, thumb rotator] in deg."""
    f = tile / (model.N_STATES - 1)
    finger = FINGER_OPEN + f * (FINGER_CLOSED - FINGER_OPEN)
    thumb = THUMB_FLEX_OPEN + f * (THUMB_FLEX_CLOSED - THUMB_FLEX_OPEN)
    return [finger, finger, finger, finger, thumb, THUMB_ROTATOR]


def angle_to_tile(finger_angle):
    """mean finger angle -> nearest grip level (inverse of grip_to_positions)."""
    f = (finger_angle - FINGER_OPEN) / (FINGER_CLOSED - FINGER_OPEN)
    return int(min(model.STATES, key=lambda k: abs(k / (model.N_STATES - 1) - f)))


# two readouts. "angle" = nearest level to mean finger angle, breaks when an object stops the fingers.
# "force" = same but touch force over FULL_GRIP_FORCE counts as 100%.
# on the bar we measured 2.2 N at 50%, 16 N at 75%, 67-73 N at 100%, so 35 N (roughly geometric
# mean of 16 and 73) splits "holding at 75%" from "squeezing at 100%".
FULL_GRIP_FORCE = 35.0


def read_level(finger_angle, touch_force, readout="angle"):
    level = angle_to_tile(finger_angle)
    if readout == "force" and touch_force > FULL_GRIP_FORCE:
        level = model.N_STATES - 1
    return level


def disable_hand_self_collision(m, hand_root="ability_hand"):
    """the hand's collision meshes overlap so w/ self contact the fingers jam on the palm.
    turn off only hand-vs-hand contacts: hand geoms get contype 2 / conaffinity 4, objects get
    both bits, so hand-vs-object still collides.
    """
    root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, hand_root)
    for g in range(m.ngeom):
        if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            continue  # visual only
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
    """scene + Ability Hand controller + the simulated api client that commands it."""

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
        """total normal force (N) over the 30 simulated touch sensors."""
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
        except ZeroDivisionError:  # its stats printout divides by run time, can be 0
            pass


class ClosedLoopGame:
    """hallway game one step at a time, the hand decides where the machine lands."""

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
    """runs the closed loop. on_step(k) gets called once step k is known (k=0 is start)."""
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

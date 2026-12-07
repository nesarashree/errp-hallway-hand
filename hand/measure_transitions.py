"""
Measure the hand's transition table P(s' | s, a) on the 5 grip levels, for each scene and
several read-out delays, and the contact force at each level. Writes data/hand_transitions.json.

For every grip level s and action a: settle the hand at s (0.5 s), command clip(s + a),
wait `settle` seconds, read the mean finger angle and round it to the nearest level.
The simulated hand is deterministic, so each table is 0/1.

    python3 hand/measure_transitions.py
"""

import json
import os

from hand_sim import ROOT, HandSim, angle_to_tile, grip_percent, model, read_level

SETTLES = [0.5, 0.05, 0.02, 0.01]


def measure(scene, settle):
    sim = HandSim(scene)
    table, table_force, angles, force = {}, {}, {}, {}
    try:
        for s in model.STATES:
            for a in model.ACTIONS:
                sim.command_grip(int(s))
                sim.run_for(0.5)
                sim.command_grip(model.clamp(s + a))
                sim.run_for(settle)
                ang = sim.finger_angle()
                f = sim.touch_force()
                table[f"{s},{a}"] = angle_to_tile(ang)
                table_force[f"{s},{a}"] = read_level(ang, f, "force")
                angles[f"{s},{a}"] = round(ang, 2)
                force[f"{s},{a}"] = round(f, 2)
    finally:
        sim.close()
    return {"next_tile": table, "next_tile_force_readout": table_force,
            "finger_angle_deg": angles, "touch_force_N": force}


def main():
    out = {"levels_percent": [grip_percent(s) for s in model.STATES], "tables": {}}
    for scene in ("free", "bar"):
        for settle in SETTLES:
            key = f"{scene}_settle{int(settle * 1000)}ms"
            out["tables"][key] = measure(scene, settle)
            for ro in ("next_tile", "next_tile_force_readout"):
                nxt = out["tables"][key][ro]
                miss = [k for k, v in nxt.items() if v != model.clamp(int(k.split(",")[0]) + int(k.split(",")[1]))]
                print(f"{key:20s} {ro:24s} pairs that miss the commanded level: {miss or 'none'}")
    path = os.path.join(ROOT, "data", "hand_transitions.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()

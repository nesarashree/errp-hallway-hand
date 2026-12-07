"""
Closed-loop games on the simulated hand (MuJoCo in the loop, no lookup tables):
every goal x several seeds, in free space and with the bar. Writes results/hand_closed_loop.json.

    python3 hand/closed_loop_eval.py
"""

import json
import os

from hand_sim import ROOT, ClosedLoopGame, HandSim, model, play

SEEDS = range(1, 7)


def main():
    out = {}
    for scene, readout in (("free", "angle"), ("bar", "angle"), ("bar", "force")):
        sim = HandSim(scene)
        try:
            for g in model.GOALS:
                games = []
                for seed in SEEDS:
                    game = ClosedLoopGame(int(g), T=20, eps=0.05, method="thompson", seed=seed, readout=readout)
                    play(sim, game, settle=0.5, hold=0.0)
                    blocked = sum(1 for st in game.steps
                                  if model.clamp(st["tile"] + st["action"]) != st["landed"])
                    games.append({"final_guess": int(game.beliefs[-1].argmax()),
                                  "belief_on_goal": float(game.beliefs[-1][g]),
                                  "final_tile": game.tiles[-1], "blocked_moves": blocked,
                                  "steps_on_goal": sum(1 for x in game.tiles[1:] if x == g),
                                  "errors": sum(st["error"] for st in game.steps)})
                out[f"{scene}|{readout}|{g}"] = games
                print(scene, readout, "goal", g, "correct guesses", sum(x["final_guess"] == g for x in games), "/", len(games),
                      " final tiles", [x["final_tile"] for x in games], " blocked moves", sum(x["blocked_moves"] for x in games))
        finally:
            sim.close()
    with open(os.path.join(ROOT, "results", "hand_closed_loop.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

"""
Run every experiment in the paper and save the numbers to results/*.json.

    python3 experiments/run_experiments.py            # everything (a few minutes)
    python3 experiments/run_experiments.py core       # just one: core | eps | drift | hand

All experiments use 2000 games per setting with common random numbers (seed 0).
"""

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from hallway import game, model  # noqa: E402

N = 2000
RESULTS = os.path.join(ROOT, "results")
METHODS = [("oracle", 1), ("thompson", 1), ("qmdp", 1), ("lookahead", 1), ("lookahead", 2), ("ignore", 1)]


def name(method, depth):
    return f"lookahead{depth}" if method == "lookahead" else method


def save(obj, fname):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, fname), "w") as f:
        json.dump(obj, f, indent=1)


def core():
    """Policies on the nominal hallway: horizon sweep at eps 0.05 and 0.3, noise sweep at T = 20."""
    out = {"T_sweep": {}, "eps_sweep": {}}
    for eps in (0.05, 0.3):
        out["T_sweep"][str(eps)] = {}
        for T in (5, 10, 20, 40):
            out["T_sweep"][str(eps)][str(T)] = {
                name(m, d): game.run(game.Setup(T=T, eps=eps, depth=d), m, N) for m, d in METHODS}
    for eps in (0.0, 0.05, 0.1, 0.2, 0.3):
        out["eps_sweep"][str(eps)] = {
            name(m, d): game.run(game.Setup(T=20, eps=eps, depth=d), m, N) for m, d in METHODS}
    save(out, "core.json")


def unknown_eps():
    """eps known / wrongly assumed 0.05 / inferred jointly with the goal."""
    out = {}
    for eps in (0.05, 0.1, 0.2, 0.3):
        out[str(eps)] = {}
        for filt in ("known", "assumed", "joint"):
            for m in ("qmdp", "thompson"):
                out[str(eps)][f"{filt}|{m}"] = game.run(game.Setup(T=20, eps=eps, filter=filt, eps_assumed=0.05), m, N)
    save(out, "unknown_eps.json")


def drift():
    """A goal that moves to a neighbouring tile with probability rho per step; T = 40, eps = 0.1."""
    out = {}
    for rho in (0.0, 0.02, 0.05, 0.1):
        out[str(rho)] = {"oracle": game.run(game.Setup(T=40, eps=0.1, rho=rho), "oracle", N)}
        for aware in (False, True):
            for m in ("qmdp", "thompson"):
                key = f"{'drift_aware' if aware else 'fixed_goal'}|{m}"
                out[str(rho)][key] = game.run(game.Setup(T=40, eps=0.1, rho=rho, drift_aware=aware), m, N)
    save(out, "drift.json")


def hand_tables():
    tables = json.load(open(os.path.join(ROOT, "data", "hand_transitions.json")))["tables"]

    def table(key):
        nxt = tables[key]["next_tile"]
        return model.deterministic_dynamics({(int(k.split(",")[0]), int(k.split(",")[1])): v for k, v in nxt.items()})

    return {"nominal": model.nominal_dynamics(), "hand_free": table("free_settle500ms"),
            "hand_bar": table("bar_settle500ms")}


def hand():
    """Model mismatch: plan with the assumed slip model or the hand's measured table."""
    worlds = hand_tables()
    out = {}
    for wname, P in worlds.items():
        for eps in (0.05, 0.3):
            out[f"{wname}|{eps}|true|oracle"] = game.run(game.Setup(T=20, eps=eps, world_P=P), "oracle", N)
            models = {"assumed": worlds["nominal"]} if wname == "nominal" else {"assumed": worlds["nominal"], "measured": P}
            for mname, PP in models.items():
                for m in ("qmdp", "thompson"):
                    st = game.Setup(T=20, eps=eps, world_P=P, planner_P=PP)
                    out[f"{wname}|{eps}|{mname}|{m}"] = game.run(st, m, N)
                    # per-goal breakdown for the figure
                    per_goal = {}
                    for g in model.GOALS:
                        idx = [i for i in range(N) if int(__import__("numpy").random.default_rng([0, i]).integers(5)) == g]
                        games = [game.play(st, m, i) for i in idx]
                        per_goal[str(g)] = {k: game.mean_ci([gm[k] for gm in games]) for k in games[0]}
                    out[f"{wname}|{eps}|{mname}|{m}"]["by_goal"] = per_goal
    save(out, "hand_mismatch.json")


EXPERIMENTS = {"core": core, "eps": unknown_eps, "drift": drift, "hand": hand}

if __name__ == "__main__":
    for key in (sys.argv[1:] or EXPERIMENTS):
        t = time.time()
        EXPERIMENTS[key]()
        print(f"{key}: done in {time.time() - t:.0f} s")

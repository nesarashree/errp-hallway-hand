"""
Run every experiment in the paper and save the numbers to results/*.json.

    python3 experiments/run_experiments.py            # everything (a few minutes)
    python3 experiments/run_experiments.py core       # just one: optimal | noise | asym | core | eps | drift | hand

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


# Published single-trial ErrP decoding rates, as (miss rate, false-alarm rate):
# monitoring an external agent, 75.8% of error and 63.2% of correct trials recognised
# (Chavarriaga & Millan 2010); interaction paradigm, >= 79% and >= 82.4% (Ferrez & Millan 2008).
ERRP_RATES = {"monitoring": (0.242, 0.368), "interaction": (0.21, 0.176)}


def asymmetric():
    """Asymmetric (published) ErrP noise: model it correctly vs assume a symmetric flip rate."""
    out = {}
    for name, (miss, fa) in ERRP_RATES.items():
        sym = round((miss + fa) / 2, 3)
        for T in (20, 40):
            for model_name, assumed in (("asymmetric", (miss, fa)), ("symmetric", sym)):
                for m, d in (("thompson", 1), ("qmdp", 1), ("lookahead", 2)):
                    st = game.Setup(T=T, eps=(miss, fa), filter="assumed", eps_assumed=assumed, depth=d)
                    out[f"{name}|{T}|{model_name}|{lbl(m, d)}"] = game.run(st, m, N)
    save(out, "asymmetric.json")


def lbl(method, depth):
    return name(method, depth)


def hand_tables():
    tables = json.load(open(os.path.join(ROOT, "data", "hand_transitions.json")))["tables"]

    def table(key, readout="next_tile"):
        nxt = tables[key][readout]
        return model.deterministic_dynamics({(int(k.split(",")[0]), int(k.split(",")[1])): v for k, v in nxt.items()})

    return {"nominal": model.nominal_dynamics(), "hand_free": table("free_settle500ms"),
            "hand_bar": table("bar_settle500ms"),
            "hand_bar_force": table("bar_settle500ms", "next_tile_force_readout")}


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


def optimal():
    """Exact Bayes-optimal regret (analytic, no sampling) for T <= 20, plus a simulated check."""
    import numpy as np
    from hallway.optimal import BayesOptimal
    out = {"exact": {}, "simulated_check": {}}
    P = model.nominal_dynamics()
    for T in (5, 10, 20):
        Q, V = model.solve(P, T)
        best = model.best_mask(Q)
        for eps in (0.0, 0.05, 0.1, 0.2, 0.3):
            t = time.time()
            o = BayesOptimal(P, T, best, eps)
            v_opt = float(np.mean([o.value(0, s, (0,) * 5) for s in model.STATES]))
            out["exact"][f"{T}|{eps}"] = {"regret": float(V[:, 0, :].mean()) - v_opt, "value": v_opt,
                                         "oracle_value": float(V[:, 0, :].mean()), "belief_states": len(o.memo),
                                         "solve_seconds": time.time() - t}
            print(f"  exact T={T} eps={eps}: regret {out['exact'][f'{T}|{eps}']['regret']:.2f} "
                  f"({len(o.memo)} states, {time.time() - t:.0f} s)", flush=True)
            del o
    out["simulated_check"]["10|0.3"] = game.run(game.Setup(T=10, eps=0.3), "optimal", N)
    save(out, "optimal.json")


def high_noise():
    """H2 near uninformative signals: eps up to 0.45 at T = 20 (exact optimum + policies),
    plus the time until the belief on the true goal first reaches 0.9 (games where it never
    does are excluded from steps_to_09 and counted in reached_09)."""
    import numpy as np
    from hallway.optimal import BayesOptimal
    out = {"exact": {}, "policies": {}}
    P = model.nominal_dynamics()
    Q, V = model.solve(P, 20)
    best = model.best_mask(Q)
    for eps in (0.4, 0.45):
        t = time.time()
        o = BayesOptimal(P, 20, best, eps)
        v_opt = float(np.mean([o.value(0, s, (0,) * 5) for s in model.STATES]))
        out["exact"][str(eps)] = {"regret": float(V[:, 0, :].mean()) - v_opt, "belief_states": len(o.memo),
                                  "solve_seconds": time.time() - t}
        print(f"  exact T=20 eps={eps}: regret {out['exact'][str(eps)]['regret']:.2f}", flush=True)
        del o
    for eps in (0.05, 0.1, 0.2, 0.3, 0.4, 0.45):
        out["policies"][str(eps)] = {}
        for m, d in METHODS:
            r = game.run(game.Setup(T=20, eps=eps, depth=d), m, N)
            out["policies"][str(eps)][name(m, d)] = r
            print(f"  eps={eps} {name(m, d):10s} regret {r['regret'][0]:6.1f}  reach0.9 {r['reached_09'][0]:.2f} "
                  f"steps {r['steps_to_09'][0]:.1f}", flush=True)
    save(out, "high_noise.json")


EXPERIMENTS = {"optimal": optimal, "noise": high_noise, "asym": asymmetric, "core": core, "eps": unknown_eps, "drift": drift, "hand": hand}

if __name__ == "__main__":
    for key in (sys.argv[1:] or EXPERIMENTS):
        t = time.time()
        EXPERIMENTS[key]()
        print(f"{key}: done in {time.time() - t:.0f} s")

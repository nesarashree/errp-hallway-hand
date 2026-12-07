"""
What does the Bayes-optimal policy do that the approximations do not?

Follow the exact optimal policy for 2000 common-random-number games and, at every belief it
visits, ask each approximate policy what it would do. Report how often its action is optimal,
the exact value lost when it is not (Q*(best) - Q*(its action)), and what the disagreements look
like (e.g. QMDP holds at the most likely goal while the optimum moves to probe).

    python3 experiments/policy_analysis.py      # -> results/policy_analysis.json
"""

import json
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from hallway import belief as bl, model  # noqa: E402
from hallway.optimal import BayesOptimal  # noqa: E402
from hallway.policies import Planner  # noqa: E402

N = 2000
NAMES = ("LEFT", "STAY", "RIGHT")


def analyse(T, eps):
    P = model.nominal_dynamics()
    Q, _ = model.solve(P, T)
    best = model.best_mask(Q)
    opt = BayesOptimal(P, T, best, eps)
    pl = Planner(P, T, best, eps)
    stats = {k: {"agree": [], "loss": []} for k in ("thompson", "qmdp", "lookahead1", "lookahead2")}
    kinds, examples = Counter(), []
    n_dec = 0
    for i in range(N):
        world = np.random.default_rng([0, i])
        me = np.random.default_rng([0, i, 1])
        g = int(world.integers(5)); s = int(world.integers(5))
        u_move, u_flip = world.random(T), world.random(T)
        m = (0,) * 5
        for t in range(T):
            w = np.array([opt.w[k] for k in m]); b = w / w.sum()
            q = np.array(opt.q_values(t, s, m)); top = q.max()
            good = q >= top - 1e-9
            loss = top - q
            n_dec += 1
            # deterministic approximations: average over their tie set
            cand = {"qmdp": b @ Q[:, t, s], "lookahead1": pl._qvalues(t, b, 1)[s], "lookahead2": pl._qvalues(t, b, 2)[s]}
            for k, v in cand.items():
                ties = v >= v.max() - 1e-9
                stats[k]["agree"].append(good[ties].mean()); stats[k]["loss"].append(loss[ties].mean())
            # Thompson: exact expectation over the sampled goal and its tie set
            ag = ls = 0.0
            for gg in range(5):
                ties = best[gg, t, s]
                ag += b[gg] * good[ties].mean(); ls += b[gg] * loss[ties].mean()
            stats["thompson"]["agree"].append(ag); stats["thompson"]["loss"].append(ls)
            # characterise QMDP disagreements
            vq = cand["qmdp"]; qties = vq >= vq.max() - 1e-9
            if not good[qties].any():
                map_g = int(np.argmax(b))
                a_opt = int(np.flatnonzero(good)[0]); a_q = int(np.flatnonzero(qties)[0])
                kinds[f"qmdp {NAMES[a_q]} / optimal {NAMES[a_opt]}"] += 1
                if len(examples) < 6 and b.max() < 0.95:
                    examples.append({"t": t, "s": s, "belief": [round(x, 3) for x in b], "map_goal": map_g,
                                     "qmdp": NAMES[a_q], "optimal": NAMES[a_opt], "Q_opt": [round(x, 2) for x in q]})
            ai = int(me.choice(np.flatnonzero(good)))
            e = bl.person_error(best, g, t, s, ai, eps, u_flip[t])
            m = opt._norm(tuple(k + (bool(not best[gg, t, s, ai]) != e) for gg, k in enumerate(m)))
            s = min(int(np.searchsorted(np.cumsum(P[s, ai]), u_move[t], side="right")), 4)
    out = {"decisions": n_dec, "kinds": dict(kinds.most_common()), "examples": examples}
    for k, v in stats.items():
        a = np.array(v["agree"]); l = np.array(v["loss"])
        out[k] = {"agree": float(a.mean()), "loss_per_decision": float(l.mean()),
                  "loss_per_game": float(l.sum() / N), "loss_when_wrong": float(l[a < 1].mean()) if (a < 1).any() else 0.0}
        print(f"  T={T} eps={eps} {k:10s} optimal action {100 * a.mean():5.1f}%  loss/game {l.sum() / N:5.2f}", flush=True)
    print("  ", dict(kinds.most_common(5)))
    return out


if __name__ == "__main__":
    res = {f"{T}|{e}": analyse(T, e) for T, e in ((10, 0.1), (10, 0.3), (20, 0.2), (20, 0.3))}
    with open(os.path.join(ROOT, "results", "policy_analysis.json"), "w") as f:
        json.dump(res, f, indent=1)

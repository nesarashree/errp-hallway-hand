"""
Can reinforcement learning discover the information-gathering policy from experience alone?

The machine never sees reward in deployment, but it can be trained in simulation (a model of
the person + hallway), where episodes do return reward. We train two Q-learners on the belief
MDP, eps = 0.3, and evaluate their greedy policies with the same 2000 common-random-number
games as every other method:

  tabular   Q(t, s, m): m = contradiction counts, the exact sufficient statistic of the
            belief (hallway/optimal.py), so Q-learning can in principle reach the optimum.
            T = 10, where the exact optimum is known.
  linear    Q(t, s, b, a) = w[t,s,a] . phi(b), phi = [1, b, b_i b_j]: semi-gradient Q-learning
            with a fixed feature map, T = 20.

    python3 experiments/rl.py        # -> results/rl.json
"""

import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from hallway import belief as bl, game, model  # noqa: E402
from hallway.optimal import BayesOptimal  # noqa: E402

EPS = 0.3
N_EVAL = 2000


class Sim:
    """Training episodes: random goal and start, nominal slips, the person's noisy signals."""

    def __init__(self, T, eps, seed):
        self.T, self.eps = T, eps
        self.P = model.nominal_dynamics()
        self.cumP = np.cumsum(self.P, axis=-1)
        self.best = model.best_mask(model.solve(self.P, T)[0])
        self.pe = (~self.best).tolist()  # pe[g][t][s][a]: goal g predicts an error
        self.R = model.R.tolist()
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.g = int(self.rng.integers(5))
        return int(self.rng.integers(5))

    def step(self, t, s, a):
        r = self.R[self.g][s][a]
        s2 = min(int(np.searchsorted(self.cumP[s, a], self.rng.random(), side="right")), 4)
        wrong = self.pe[self.g][t][s][a]
        u = self.rng.random()
        e = (u >= self.eps) if wrong else (u < self.eps)
        return r, s2, e


def epsilon_greedy(q, explore, rng):
    if rng.random() < explore:
        return int(rng.integers(3))
    top = max(q)
    return int(rng.choice([i for i, x in enumerate(q) if x >= top - 1e-9]))


# ----------------------------------------------------------------- tabular on counts
def train_tabular(T, episodes, checkpoints, seed=0):
    sim = Sim(T, EPS, seed)
    helper = BayesOptimal(sim.P, T, sim.best, EPS)  # only for count normalisation
    Q, N = {}, {}
    curve = []
    t0 = time.time()
    for k in range(1, episodes + 1):
        explore = max(0.05, 1.0 - k / (0.5 * episodes))
        s, m = sim.reset(), (0,) * 5
        for t in range(T):
            key = (t, s, m)
            q = Q.setdefault(key, [0.0, 0.0, 0.0])
            a = epsilon_greedy(q, explore, sim.rng)
            r, s2, e = sim.step(t, s, a)
            m2 = helper._norm(tuple(x + (sim.pe[g][t][s][a] != e) for g, x in enumerate(m)))
            target = r + (max(Q.get((t + 1, s2, m2), (0.0, 0.0, 0.0))) if t + 1 < T else 0.0)
            n = N[(key, a)] = N.get((key, a), 0) + 1
            q[a] += (target - q[a]) / n ** 0.6
            s, m = s2, m2
        if k in checkpoints:
            def policy(b, t, s, rng, Q=Q):
                q = Q.get((t, s, helper.counts_from_belief(b)), [0.0, 0.0, 0.0])
                top = max(q)
                return int(rng.choice([i for i, x in enumerate(q) if x >= top - 1e-9]))
            res = game.run(game.Setup(T=T, eps=EPS), policy, N_EVAL)
            curve.append({"episodes": k, "regret": res["regret"], "correct": res["correct"],
                          "states_visited": len(Q), "train_seconds": time.time() - t0})
            print(f"  tabular T={T}: {k:>8d} episodes, regret {res['regret'][0]:6.1f} +- {res['regret'][1]:.1f}, "
                  f"{len(Q)} states", flush=True)
    return curve


# ----------------------------------------------------------------- linear features
def features(b):
    return np.concatenate(([1.0], b, np.outer(b, b)[np.triu_indices(5)]))


def train_linear(T, episodes, checkpoints, seed=0, alpha=0.1):
    sim = Sim(T, EPS, seed)
    nf = len(features(np.full(5, 0.2)))
    W = np.zeros((T, 5, 3, nf))
    curve = []
    t0 = time.time()
    for k in range(1, episodes + 1):
        explore = max(0.05, 1.0 - k / (0.5 * episodes))
        step = alpha / (1 + k / (0.1 * episodes))
        s, b = sim.reset(), np.full(5, 0.2)
        phi = features(b)
        for t in range(T):
            q = W[t, s] @ phi
            a = epsilon_greedy(q.tolist(), explore, sim.rng)
            r, s2, e = sim.step(t, s, a)
            b2 = bl.update(b, sim.best, t, s, a, e, EPS)
            phi2 = features(b2)
            target = r + ((W[t + 1, s2] @ phi2).max() if t + 1 < T else 0.0)
            W[t, s, a] += step * (target - q[a]) * phi / (phi @ phi)
            s, b, phi = s2, b2, phi2
        if k in checkpoints:
            def policy(b, t, s, rng, W=W.copy()):
                q = W[t, s] @ features(b)
                return int(rng.choice(np.flatnonzero(q >= q.max() - 1e-9)))
            res = game.run(game.Setup(T=T, eps=EPS), policy, N_EVAL)
            curve.append({"episodes": k, "regret": res["regret"], "correct": res["correct"],
                          "train_seconds": time.time() - t0})
            print(f"  linear  T={T}: {k:>8d} episodes, regret {res['regret'][0]:6.1f} +- {res['regret'][1]:.1f}", flush=True)
    return curve


if __name__ == "__main__":
    out = {"eps": EPS}
    cps = {10 ** 3, 10 ** 4, 10 ** 5, 5 * 10 ** 5}
    out["tabular_T10"] = train_tabular(10, 5 * 10 ** 5, cps)
    out["linear_T20"] = train_linear(20, 2 * 10 ** 5, {10 ** 3, 10 ** 4, 5 * 10 ** 4, 2 * 10 ** 5})
    with open(os.path.join(ROOT, "results", "rl.json"), "w") as f:
        json.dump(out, f, indent=1)

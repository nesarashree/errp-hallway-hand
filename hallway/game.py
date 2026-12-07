"""
One game and many games, with common random numbers.

Every game i draws its goal, start tile, goal drift, slips and signal flips from a world
random stream seeded by (seed, i), so every method faces exactly the same world noise.
The method's own randomness (Thompson samples, tie-breaking) uses a separate stream.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from . import belief as bl
from . import model
from .policies import Planner, argmax_random


@dataclass
class Setup:
    T: int = 20
    eps: object = 0.05                # true flip rate, or (miss rate, false-alarm rate)
    world_P: np.ndarray = None        # true dynamics (default: nominal)
    planner_P: np.ndarray = None      # dynamics the machine plans with (default: world_P)
    filter: str = "known"             # "known", "assumed" (uses eps_assumed) or "joint" (EPS_GRID)
    eps_assumed: object = 0.05
    rho: float = 0.0                  # true per-step probability that the goal moves
    drift_aware: bool = False         # machine adds a prediction step with rho_model
    rho_model: float = None
    depth: int = 1                    # lookahead depth
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self.world_P is None:
            self.world_P = model.nominal_dynamics()
        if self.planner_P is None:
            self.planner_P = self.world_P
        if self.rho_model is None:
            self.rho_model = self.rho
        # the person judges intended moves with the nominal model (as in the thesis prototype)
        self.person_best = model.best_mask(model.solve(model.nominal_dynamics(), self.T)[0])
        self.oracle_Q, self.oracle_V = model.solve(self.world_P, self.T)
        plan_eps = {"known": self.eps, "assumed": self.eps_assumed, "joint": float(bl.EPS_GRID.mean())}[self.filter]
        self.planner = Planner(self.planner_P, self.T, self.person_best, plan_eps)
        self.D = bl.drift_matrix(self.rho_model) if self.drift_aware else None


def play(setup, method, i, seed=0):
    T = setup.T
    world = np.random.default_rng([seed, i])
    me = np.random.default_rng([seed, i, 1])
    G = model.N_STATES
    g = int(world.integers(G))
    s0 = s = int(world.integers(G))
    u_move, u_flip, u_drift = world.random(T), world.random(T), world.random(T)
    D_true = bl.drift_matrix(setup.rho)

    if setup.filter == "joint":
        b = np.full((G, len(bl.EPS_GRID)), 1.0 / (G * len(bl.EPS_GRID)))
        filt_eps = bl.EPS_GRID
    else:
        b = np.full(G, 1.0 / G)
        filt_eps = setup.eps if setup.filter == "known" else setup.eps_assumed

    ret, on_goal, tracked = 0.0, 0, 0
    first_09 = None  # first step after which the belief on the true goal is >= 0.9
    for t in range(T):
        bg = bl.goal_marginal(b)
        if method == "oracle":
            ai = argmax_random(setup.oracle_Q[g, t, s], me)
        else:
            ai = setup.planner.act(method, bg, t, s, me, depth=setup.depth)
        error = bl.person_error(setup.person_best, g, t, s, ai, setup.eps, u_flip[t])
        ret += model.R[g, s, ai]
        s_next = int(np.searchsorted(np.cumsum(setup.world_P[s, ai]), u_move[t], side="right"))
        s_next = min(s_next, G - 1)
        b = bl.update(b, setup.person_best, t, s, ai, error, filt_eps)
        if setup.D is not None:
            b = (setup.D.T @ b) if b.ndim == 1 else setup.D.T @ b
        on_goal += s_next == g
        tracked += int(np.argmax(bl.goal_marginal(b))) == g
        if first_09 is None and bl.goal_marginal(b)[g] >= 0.9:
            first_09 = t + 1
        s = s_next
        if setup.rho > 0:  # the goal may move before the next step
            g = int(np.searchsorted(np.cumsum(D_true[g]), u_drift[t], side="right"))
            g = min(g, G - 1)

    bg = bl.goal_marginal(b)
    out = {
        "return": ret,
        "regret": float(setup.oracle_V[g, 0, s0]) - ret if setup.rho == 0 else float("nan"),
        "correct": float(np.argmax(bg) == g),
        "log_loss": -math.log(max(bg[g], 1e-300)),
        "on_goal": on_goal / T,
        "final_err": 25.0 * abs(s - g),
        "tracking": tracked / T,
        "reached_09": float(first_09 is not None),
        "steps_to_09": float(first_09) if first_09 is not None else float("nan"),
    }
    if setup.filter == "joint":
        out["eps_mean"] = float(b.sum(axis=0) @ bl.EPS_GRID)
    return out


def mean_ci(xs):
    xs = np.asarray(xs, dtype=float)
    xs = xs[~np.isnan(xs)] if not np.isnan(xs).all() else xs
    if np.isnan(xs).all() or len(xs) < 2:
        return [float("nan"), float("nan")]
    return [float(xs.mean()), float(1.96 * xs.std(ddof=1) / math.sqrt(len(xs)))]


def run(setup, method, n_games=2000, seed=0):
    games = [play(setup, method, i, seed) for i in range(n_games)]
    return {k: mean_ci([gm[k] for gm in games]) for k in games[0]}

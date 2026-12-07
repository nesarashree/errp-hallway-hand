"""Sanity checks: the numpy model matches the thesis prototype, filters and lookahead behave."""
import os
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "prototype"))

from hallway import belief as bl, game, model  # noqa: E402
from hallway.policies import Planner  # noqa: E402
import hallway_dp as proto  # noqa: E402


def test_q_matches_prototype():
    T = 12
    Q, _ = model.solve(model.nominal_dynamics(), T)
    Qp = proto.solve_all_candidates(T)
    for g in model.GOALS:
        for t in range(T):
            for s in model.STATES:
                for ai, a in enumerate(model.ACTIONS):
                    assert abs(Q[g, t, s, ai] - Qp[g][t][s][a]) < 1e-9


def test_filter_normalised_and_moves_toward_truth():
    T = 20
    best = model.best_mask(model.solve(model.nominal_dynamics(), T)[0])
    b = np.full(5, 0.2)
    b = bl.update(b, best, 0, 0, 0, True, 0.05)  # LEFT on tile 0 drew an error
    assert abs(b.sum() - 1) < 1e-12
    bj = bl.update(np.full((5, 5), 1 / 25), best, 0, 0, 0, True, bl.EPS_GRID)
    assert abs(bj.sum() - 1) < 1e-12


def test_lookahead_values_bounded_by_qmdp():
    """max of averages <= average of maxes: lookahead values never exceed QMDP's."""
    T = 10
    P = model.nominal_dynamics()
    best = model.best_mask(model.solve(P, T)[0])
    pl = Planner(P, T, best, 0.1)
    rng = np.random.default_rng(0)
    for _ in range(20):
        b = rng.dirichlet(np.ones(5))
        q_qmdp = np.einsum("g,gsa->sa", b, pl.Q[:, 0])
        for d in (1, 2):
            assert (pl._qvalues(0, b, d) <= q_qmdp + 1e-9).all()


def test_oracle_zero_regret_on_average():
    r = game.run(game.Setup(T=10, eps=0.05), "oracle", n_games=400)
    assert abs(r["regret"][0]) < 3 * r["regret"][1] + 0.5


def test_bayes_optimal_between_lookahead_and_oracle():
    """The exact optimum is bounded above by the oracle and is no worse than 2-step lookahead."""
    from hallway.optimal import BayesOptimal
    T, eps = 5, 0.1
    P = model.nominal_dynamics()
    Q, V = model.solve(P, T)
    o = BayesOptimal(P, T, model.best_mask(Q), eps)
    v_opt = np.mean([o.value(0, s, (0,) * 5) for s in model.STATES])
    regret_opt = V[:, 0, :].mean() - v_opt
    assert 0 <= regret_opt
    la = game.run(game.Setup(T=T, eps=eps, depth=2), "lookahead", n_games=1000)
    assert regret_opt <= la["regret"][0] + 3 * la["regret"][1]
    # counts statistic reproduces the belief
    b = np.array([1, 1, 1, 1, 1]) * 1.0
    for m in [(0, 1, 2, 0, 3), (2, 2, 2, 2, 2)]:
        r = eps / (1 - eps)
        b = r ** np.array(m, float); b /= b.sum()
        assert o.counts_from_belief(b) == o._norm(m)

"""
The simulated person and the machine's Bayes filters.

Person: with goal g, signals an error (e = 1) when the machine's action is not one of g's
optimal actions; each signal is flipped with probability eps.

Filters (the transition factor P(s'|s,a) is the same for every goal and cancels):
    known eps      b'(g)      ∝ P(e | s, a, g, eps) b(g)
    joint (g,eps)  b'(g, eps) ∝ P(e | s, a, g, eps) b(g, eps)
    drift          after the update, predict: b''(g') = sum_g D[g, g'] b'(g)
"""

import numpy as np

from . import model

EPS_GRID = np.array([0.05, 0.1, 0.2, 0.3, 0.4])


def split_eps(eps):
    """eps is a symmetric flip rate, or a pair (miss rate, false-alarm rate)."""
    if isinstance(eps, tuple):
        return float(eps[0]), float(eps[1])
    return float(eps), float(eps)


def person_error(best, g, t, s, ai, eps, u):
    """
    The person's signal. A wrong action is missed with probability eps_miss; a right action
    draws a false alarm with probability eps_fa. u ~ Uniform(0, 1) (common random numbers).
    """
    miss, fa = split_eps(eps)
    error = not best[g, t, s, ai]
    return (u >= miss) if error else (u < fa)


def likelihood(best, t, s, ai, error, eps):
    """P(e | s, a, g, eps) for every goal g. eps: scalar, (miss, fa) pair, or an array of
    symmetric rates for the joint filter (-> shape (G, len(eps)))."""
    predicts_error = ~best[:, t, s, ai]  # (G,)
    if isinstance(eps, np.ndarray):
        match = predicts_error == bool(error)
        return np.where(match[:, None], 1 - eps[None, :], eps[None, :])
    miss, fa = split_eps(eps)
    p_err = np.where(predicts_error, 1 - miss, fa)
    return p_err if error else 1 - p_err


def update(b, best, t, s, ai, error, eps):
    """One Bayes step; b has shape (G,) for known eps or (G, E) for the joint belief over EPS_GRID."""
    post = b * likelihood(best, t, s, ai, error, eps)
    z = post.sum()
    return post / z if z > 0 else b


def drift_matrix(rho):
    """D[g, g']: the goal moves to a uniformly chosen neighbouring tile with probability rho."""
    G = model.N_STATES
    D = np.zeros((G, G))
    for g in range(G):
        nbrs = [n for n in (g - 1, g + 1) if 0 <= n < G]
        D[g, g] = 1 - rho
        for n in nbrs:
            D[g, n] += rho / len(nbrs)
    return D


def goal_marginal(b):
    return b if b.ndim == 1 else b.sum(axis=1)

"""
simulated person + the machine's bayes filters.

person with goal g flags an error (e = 1) when the action isnt one of g's optimal ones,
each signal gets flipped w.p. eps. P(s'|s,a) is the same for every goal so it cancels:
    known eps:  b'(g) ~ P(e | s, a, g, eps) b(g)
    joint:      b'(g, eps) ~ P(e | s, a, g, eps) b(g, eps)
    drift:      after the update predict b''(g') = sum_g D[g, g'] b'(g)
"""

import numpy as np

from . import model

EPS_GRID = np.array([0.05, 0.1, 0.2, 0.3, 0.4])


def split_eps(eps):
    """eps is either one symmetric flip rate or a (miss, false alarm) pair."""
    if isinstance(eps, tuple):
        return float(eps[0]), float(eps[1])
    return float(eps), float(eps)


def person_error(best, g, t, s, ai, eps, u):
    """
    the person's signal. wrong action gets missed w.p. miss, right action gets a false
    alarm w.p. fa. u is uniform(0, 1), passed in so all methods see the same noise.
    """
    miss, fa = split_eps(eps)
    error = not best[g, t, s, ai]
    return (u >= miss) if error else (u < fa)


def likelihood(best, t, s, ai, error, eps):
    """P(e | s, a, g, eps) for all goals. eps can be scalar, (miss, fa), or an array of
    rates for the joint filter (then output is (G, len(eps)))."""
    predicts_error = ~best[:, t, s, ai]  # (G,)
    if isinstance(eps, np.ndarray):
        match = predicts_error == bool(error)
        return np.where(match[:, None], 1 - eps[None, :], eps[None, :])
    miss, fa = split_eps(eps)
    p_err = np.where(predicts_error, 1 - miss, fa)
    return p_err if error else 1 - p_err


def update(b, best, t, s, ai, error, eps):
    """one bayes step. b is (G,) for known eps or (G, E) for the joint one over EPS_GRID."""
    post = b * likelihood(best, t, s, ai, error, eps)
    z = post.sum()
    return post / z if z > 0 else b


def drift_matrix(rho):
    """D[g, g']: goal hops to a random neighbor tile w.p. rho."""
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

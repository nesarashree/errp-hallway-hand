"""
the machine's policies. each takes belief b (G,), stage t, tile s and returns an action
index into model.ACTIONS, ties broken randomly.
    oracle     knows the goal (regret baseline)
    thompson   sample goal from b, play its best action (bayesian control rule, Ortega & Braun 2010)
    qmdp       argmax_a sum_g b(g) Q_g(t, s, a) (Littman et al. 1995)
    lookahead  exact branching over next d (signal, tile) pairs, QMDP at the leaves
    optimal    exact bayes-optimal, see optimal.py (known symmetric eps only)
    ignore     random goal from uniform prior every step, never looks at signals
"""

import numpy as np

from . import model


def argmax_random(values, rng, tol=1e-9):
    top = values.max()
    return int(rng.choice(np.flatnonzero(values >= top - tol)))


class Planner:
    """what the machine thinks the world is: dynamics P, values Q, and the person model."""

    def __init__(self, P, T, person_best, eps):
        self.P, self.T = P, T
        self.Q, _ = model.solve(P, T)
        self.best = model.best_mask(self.Q)
        self.person_best = person_best  # used to predict the person's signals
        self.eps = eps

    def _leaf(self, t, B):
        """QMDP value of each tile for a batch of beliefs, (..., G) -> (..., S)."""
        if t >= self.T:
            return np.zeros(B.shape[:-1] + (model.N_STATES,))
        return np.einsum("...g,gsa->...sa", B, self.Q[:, t]).max(axis=-1)

    def _qvalues(self, t, B, depth):
        """lookahead values for a batch of beliefs, (..., G) -> (..., S, A)."""
        if t >= self.T:
            return np.zeros(B.shape[:-1] + (model.N_STATES, model.N_ACTIONS))
        miss, fa = (self.eps if isinstance(self.eps, tuple) else (self.eps, self.eps))
        like_err = np.where(~self.person_best[:, t], 1 - miss, fa)  # P(e=1 | g, s, a): (G, S, A)
        r = np.einsum("...g,gsa->...sa", B, model.R)
        cont = 0.0
        for like in (like_err, 1 - like_err):  # e = 1, e = 0
            pe = np.einsum("...g,gsa->...sa", B, like)  # (..., S, A)
            post = B[..., None, None, :] * np.moveaxis(like, 0, -1)  # (..., S, A, G)
            safe = np.where(pe > 0, pe, 1.0)[..., None]
            post = np.where(pe[..., None] > 0, post / safe, B[..., None, None, :])
            if depth <= 1:
                v_next = self._leaf(t + 1, post)  # (..., S, A, S')
            else:
                v_next = self._qvalues(t + 1, post, depth - 1).max(axis=-1)
            cont = cont + pe * np.einsum("sap,...sap->...sa", self.P, v_next)
        return r + cont

    def act(self, method, b, t, s, rng, g_true=None, depth=1):
        if callable(method):  # learned policy, method(b, t, s, rng) -> action
            return method(b, t, s, rng)
        if method == "oracle":
            return argmax_random(self.Q[g_true, t, s], rng)
        if method == "thompson":
            g = int(rng.choice(model.N_STATES, p=b))
            return argmax_random(self.Q[g, t, s], rng)
        if method == "qmdp":
            return argmax_random(b @ self.Q[:, t, s], rng)
        if method == "lookahead":
            return argmax_random(self._qvalues(t, b, depth)[s], rng)
        if method == "optimal":
            if getattr(self, "_optimal", None) is None:
                from .optimal import BayesOptimal
                self._optimal = BayesOptimal(self.P, self.T, self.person_best, self.eps)
            return self._optimal.act(b, t, s, rng)
        if method == "ignore":
            g = int(rng.integers(model.N_STATES))
            return argmax_random(self.Q[g, t, s], rng)
        raise ValueError(method)

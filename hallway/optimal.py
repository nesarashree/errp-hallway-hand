"""
exact bayes-optimal policy for the hallway (known, symmetric eps).

trick: with symmetric flips the belief is just a small integer vector. each step multiplies
goal g's weight by (1 - eps) if g predicted the signal and by eps if not, so
    b_t(g) ~ b_0(g) * r^m_g,  r = eps / (1 - eps)
where m_g = # of signals that contradicted g. only differences matter, so the belief mdp
state is (t, s, m - min(m)), which is finite. then backward induction:
    V(t, s, m) = max_a [ sum_g b(g) R(s,a;g)
                         + sum_e P(e | b,s,a) sum_s' P(s'|s,a) V(t+1, s', m + inc(e)) ]
inc_g(e) = 1 when g disagrees with e. counts capped at K where r^K < 1e-12, so a goal at
the cap is basically ruled out.
"""

import math
import sys

import numpy as np

from . import model

sys.setrecursionlimit(10000)


class BayesOptimal:
    def __init__(self, P, T, person_best, eps, tol=1e-12):
        self.T, self.eps = T, eps
        self.r = eps / (1 - eps) if eps > 0 else 0.0
        self.K = 1 if self.r == 0 else int(math.ceil(math.log(tol) / math.log(self.r)))
        G, S, A = model.N_STATES, model.N_STATES, model.N_ACTIONS
        # plain python lists bc the recursion hits tons of states and numpy per call is slow
        self.pe = [[[tuple(bool(not person_best[g, t, s, a]) for g in range(G)) for a in range(A)]
                    for s in range(S)] for t in range(T)]
        self.R = [[[float(model.R[g, s, a]) for g in range(G)] for a in range(A)] for s in range(S)]
        self.P = [[[(sp, float(P[s, a, sp])) for sp in range(S) if P[s, a, sp] > 0] for a in range(A)] for s in range(S)]
        self.w = [self.r ** k if k < self.K else 0.0 for k in range(self.K + 1)]
        self.memo = {}

    def _norm(self, m):
        lo = min(m)
        return tuple(min(x - lo, self.K) for x in m)

    def q_values(self, t, s, m):
        """exact Q*(t, s, belief(m), a) for the 3 actions."""
        w = [self.w[k] for k in m]
        z = sum(w)
        b = [x / z for x in w]
        eps = self.eps
        out = []
        for a in range(model.N_ACTIONS):
            pe = self.pe[t][s][a]
            q = sum(bg * rg for bg, rg in zip(b, self.R[s][a]))
            if t + 1 < self.T:
                p1 = sum(bg * ((1 - eps) if pg else eps) for bg, pg in zip(b, pe))
                for e, pe_e in ((True, p1), (False, 1 - p1)):
                    if pe_e <= 0:
                        continue
                    m2 = self._norm(tuple(k + (pg != e) for k, pg in zip(m, pe)))
                    q += pe_e * sum(p * self.value(t + 1, sp, m2) for sp, p in self.P[s][a])
            out.append(q)
        return out

    def value(self, t, s, m):
        key = (t, s, m)
        v = self.memo.get(key)
        if v is None:
            v = max(self.q_values(t, s, m)) if t < self.T else 0.0
            self.memo[key] = v
        return v

    def counts_from_belief(self, b):
        """get the counts back from a belief (exact up to float error)."""
        if self.r == 0:
            return tuple(0 if x > 0 else self.K for x in b)
        top = max(b)
        return self._norm(tuple(self.K if x <= 0 else int(round(math.log(x / top) / math.log(self.r))) for x in b))

    def act(self, b, t, s, rng):
        q = np.array(self.q_values(t, s, self.counts_from_belief(b)))
        top = q.max()
        return int(rng.choice(np.flatnonzero(q >= top - 1e-9)))

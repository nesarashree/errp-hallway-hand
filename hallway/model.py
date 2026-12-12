"""
the hallway pomdp: 5 tiles (grip levels on the hand), LEFT / STAY / RIGHT, hidden goal g.
same model as my thesis prototype, just in numpy. P[s, a, s'] transitions, R[g, s, a] reward,
Q[g, t, s, a] optimal values per goal from backward induction.
"""

import numpy as np

N_STATES = 5
STATES = np.arange(N_STATES)
ACTIONS = (-1, 0, +1)
ACTION_NAMES = ("LEFT", "STAY", "RIGHT")
N_ACTIONS = len(ACTIONS)
GOALS = STATES  # every tile is a candidate goal

P_INTENDED = 0.9
P_SLIP_EACH = 0.05
BIG_REWARD = 10.0


def clamp(s):
    return max(0, min(N_STATES - 1, s))


def nominal_dynamics():
    """0.9 / 0.05 / 0.05 slip model. anything that would fall off the end stays at the wall."""
    P = np.zeros((N_STATES, N_ACTIONS, N_STATES))
    for s in STATES:
        for ai, a in enumerate(ACTIONS):
            P[s, ai, clamp(s + a)] += P_INTENDED
            P[s, ai, clamp(s + a + 1)] += P_SLIP_EACH
            P[s, ai, clamp(s + a - 1)] += P_SLIP_EACH
    return P


def deterministic_dynamics(next_tile):
    """next_tile[(s, a)] -> s', e.g. a transition table measured on the actual hand."""
    P = np.zeros((N_STATES, N_ACTIONS, N_STATES))
    for s in STATES:
        for ai, a in enumerate(ACTIONS):
            P[s, ai, next_tile[(int(s), a)]] = 1.0
    return P


def reward_table():
    """+10 for staying on goal, +1 if the intended move gets closer, -1 otherwise."""
    R = np.zeros((N_STATES, N_STATES, N_ACTIONS))
    for g in GOALS:
        for s in STATES:
            for ai, a in enumerate(ACTIONS):
                nxt = clamp(s + a)
                if s == g and nxt == g:
                    R[g, s, ai] = BIG_REWARD
                else:
                    R[g, s, ai] = 1.0 if abs(nxt - g) < abs(s - g) else -1.0
    return R


R = reward_table()


def solve(P, T):
    """backward induction for all goals. returns Q[g, t, s, a] and V[g, t, s], V[:, T] = 0."""
    Q = np.zeros((N_STATES, T, N_STATES, N_ACTIONS))
    V = np.zeros((N_STATES, T + 1, N_STATES))
    for t in range(T - 1, -1, -1):
        Q[:, t] = R + np.einsum("sap,gp->gsa", P, V[:, t + 1])
        V[:, t] = Q[:, t].max(axis=-1)
    return Q, V


def best_mask(Q, tol=1e-9):
    """True where a is one of goal g's optimal actions."""
    return Q >= Q.max(axis=-1, keepdims=True) - tol

# ENVIRONMENT SETUP: hallway of 5 tiles: [0] [1] [2] [3] [4], 3 actions: LEFT, STAY or RIGHT
N_STATES = 5
states = list(range(N_STATES))
ACTIONS = [-1, 0, +1]  # 0 = STAY (new)
ACTION_NAMES = {-1: "LEFT", 0: "STAY", +1: "RIGHT"}

# movement is noisy
# NOTE: for STAY, the "intended" tile is the tile you are on, so the button can still nudge you 1 tile either way
P_INTENDED = 0.9
P_NOISE_EACH = 0.05

def clamp(s):
    return max(0, min(N_STATES - 1, s))

def transition_probs(s, a):
    """
    environment: P(s' | s, a) as a dict {next_tile: probability}
    NOTE: fixed "lookup table", it never depends on the policy or on the reward, it is just how the world responds to an action!
    """
    intended_next = clamp(s + a)
    neighbor_1 = clamp(s + a + 1)  # overshoot
    neighbor_2 = clamp(s + a - 1)  # undershoot

    probs = {}
    for s_prime in [intended_next, neighbor_1, neighbor_2]:
        probs[s_prime] = probs.get(s_prime, 0.0)  # every possible landing tile starts at 0
    # near the walls two outcomes can be the same tile, so we ADD the probabilities instead of overwriting!
    probs[intended_next] += P_INTENDED
    probs[neighbor_1] += P_NOISE_EACH
    probs[neighbor_2] += P_NOISE_EACH
    return probs

def sample_state(probs, rng):
    """Roll a weighted die over the possible landing tiles and return the one the machine actually lands on"""
    tiles = list(probs.keys())        # the tiles you could land on, e.g. [3, 4, 2]
    chances = list(probs.values())    # how likely each one is, e.g. [0.9, 0.05, 0.05]

    picks = rng.choices(tiles, weights=chances, k=1)   # roll the weighted die once -> a list like [3]
    landed_on = picks[0]              # take the one tile out of that list

    return landed_on

BIG_REWARD = 10.0
def reward(s, a, goal):
    """
    immediate reward for taking action a in tile s, for a given goal tile
    +10 if you are already ON the goal and your action keeps you there
    +1 if the action moves you closer to the goal, -1 otherwise
    """
    s_next = clamp(s + a)  # where the action is *meant* to take you
    if s == goal and s_next == goal:
        return BIG_REWARD
    moves_closer = abs(s_next - goal) < abs(s - goal)
    return 1.0 if moves_closer else -1.0

def build_reward_table(goal):
    """R[s][a] for one value of the goal"""
    R = {} # R will map tile to {action: reward}
    for s in states:                
        R[s] = {}                
        for a in ACTIONS:        
            R[s][a] = reward(s, a, goal)  
    return R

# FINITE-HORIZON DYNAMIC PROGRAMMING!
HORIZON = 12  # T: number of steps in the game - NOTE: v3 uses t=20 steps

def backward_induction(R, T):
    """
    compute Q-tables: solve the T-step game for reward table R, return (V, Q)
    start at the END, where nothing is left to earn (V[T][s] = 0) then fill in one stage at a time, moving backward:
    
    Q[t][s][a] = R(s,a) + sum_{s'} P(s'|s,a) * V[t+1][s']
    V[t][s] = max_a Q[t][s][a] (keep the best)

    1. goal gives you a reward table: +1 for stepping closer, +10 for staying on the goal
    2. Bellman’s equation turns that reward table into Q values: for each tile, stage and action, how much total reward you expect from here if you play well (backward-fill table)
    3. best action on each tile and stage is the one with the highest Q - that’s what the agent does
    """
    V = [None] * (T + 1)
    Q = [None] * T
    V[T] = {s: 0.0 for s in states}  # nothing left to earn after the last step

    for t in range(T - 1, -1, -1):  # T-1, T-2, ..., 0  (backward in time)
        Q[t] = {}
        V[t] = {}
        for s in states:
            Q[t][s] = {}
            for a in ACTIONS:
                probs = transition_probs(s, a)
                # weighted average of next-stage values over where the noisy move might actually land us
                expected_future = sum(p * V[t + 1][sp] for sp, p in probs.items())
                Q[t][s][a] = R[s][a] + expected_future
            V[t][s] = max(Q[t][s].values())
    return V, Q

def best_actions(q_for_state, tol=1e-9):
    """action(s) with the highest Q val"""
    top = max(q_for_state.values())
    return [a for a, q in q_for_state.items() if q >= top - tol]

GOAL_CANDIDATES = list(states)  # candidates = every possible goal tile

def solve_all_candidates(T):
    """
    solve the T-step game once for each candidate goal, returns {goal: Q}
    """
    Q_by_goal = {} # map goal -> that goal's Q table
    for g in GOAL_CANDIDATES:                      
        R = build_reward_table(g) 
        V, Q = backward_induction(R, T) # solve the T-step game (returns V and Q)
        Q_by_goal[g] = Q                           
    return Q_by_goal

def main():
    print()

if __name__ == "__main__":
    main()
"""
- a MACHINE walks the tiles and a HUMAN with a hidden goal watches it and emits an error signal whenever the machine does something the human would NOT have done!
- the machine keeps a belief about the human's goal, updates it from the error signal (Bayes)
- it picks its next goal by SAMPLING from that belief (Thompson sampling = Bayesian Control Rule)

imports and reuses functions from Bellman_v2.p: ACTIONS, clamp, transition_probs, sample_state, solve_all_candidates, best_actions, GOAL_CANDIDATES, ACTION_NAMES
"""

import random
import hallway_dp as b 

epsilon = 0.05 # chance the error signal is "wrong" (a missed error or a false alarm, epsilon = 0.05)
# basically, a small error probability that keeps every likelihood above zero, so one unlucky update can never permanently rule out the true goal!
T = 20 # steps in one game

# HUMAN (has the hidden goal and only watches)
def deviates(Q_goal, t, s, a):
    """
    TRUE if action a is NOT one of the best actions for a human whose goal has this Q table, at stage t on tile s
    """
    return a not in b.best_actions(Q_goal[t][s])


def human_error_signal(human_Q, t, s, a, rng):
    """
    human's error signal when watching the machine do action a on tile s at stage t
    NOTE: with probability e it comes out flipped so no goal ever gets probability exactly 0 after one signal.
    """
    error = deviates(human_Q, t, s, a)
    if rng.random() < epsilon:
        error = not error
    return error


# MACHINE'S BELIEF ABOUT HUMAN'S GOAL (Bayes)

def error_likelihood(Q_g, t, s, a, error):
    """
    P(error signal | human's goal is g, machine did a on tile s at stage t)
    NOTE: the returned score # is how well goal g explains what happened
    """
    if deviates(Q_g, t, s, a): # a goal-g human WOULD object to this move
        if error == True: #...and human signaled an error = MATCH! (goal g predicted this, so high score)              
            return 1 - epsilon            
        else:                    
            return epsilon
    else: # a goal-g human would NOT object
        if error == True: # ...but the human signaled an error (goal g expected silence and got a complaint, so low score)
            return epsilon 
        else:                          
            return 1 - epsilon           


def update_belief(belief, t, s_prev, a_prev, s, a, error, Q_by_goal):
    """
    b_t(g) = b_{t-1}(g) * P(S_t = s | S_{t-1} = s_prev, A_{t-1} = a_prev) * P(A_t = a | S_t = s, b_{t-1}) * P(H_t = error | A_t = a, S_t = s, G = g) / NC
    """
    # factor 1: the world's move, aka how likely was landing on tile s after (s_prev, a_prev)? same number for every goal g!
    if s_prev is None:  # step 0: there is no previous move, the start tile is given
        p_world = 1
    else:
        p_world = b.transition_probs(s_prev, a_prev)[s]

    # factor 2: the machine's action (Thompson sampling) - sample a goal from the belief, then pick one of its best actions at random
    p_action = 0
    for g2 in belief:
        best = b.best_actions(Q_by_goal[g2][t][s])
        if a in best:
            p_action += belief[g2] * (1 / len(best))

    # factor 3: the human's response, which DOES depend on the goal g!
    numerator = {}
    for g in belief:
        L_g = error_likelihood(Q_by_goal[g], t, s, a, error)
        numerator[g] = belief[g] * p_world * p_action * L_g

    denominator = sum(numerator.values())  # NC

    new_belief = {}
    for g in belief:
        new_belief[g] = numerator[g] / denominator
    return new_belief


# MACHINE'S CHOICE OF GOAL
def sample_goal(belief, rng):
    """draw ONE goal at random, with probability equal to its belief"""
    goals = list(belief.keys())
    return rng.choices(goals, weights=[belief[g] for g in goals], k=1)[0]

def run_game(human_goal, T=T, start=0, rng=None, Q_by_goal=None):
    """
    returns (steps, history): steps[k] is a dict of what happened at step k, history[k] is the machine's belief after k steps (history[0] = the prior)
    """
    # NOTE: Q-table = scoring chart: for each situation and each possible move, how good is that move if you want a particular goal? 
    # machine uses it to find the best move, and to check whether a person with goal g would object to a move

    rng = rng or random.Random()
    Q_by_goal = Q_by_goal or b.solve_all_candidates(T) # builds one Q table for each of the five goals.
    human_Q = Q_by_goal[human_goal]   # the human's expectations come from their true goal

    belief = {g: 1.0 / len(b.GOAL_CANDIDATES) for g in b.GOAL_CANDIDATES} # uniform prior belief
    history = [belief]
    steps = []
    s = start
    s_prev = None  # no previous tile or action at step 0
    a_prev = None

    """
    BCR as in the thesis: waterfall game loop (sample/select action, observe outcome/get next env state, roll forward Q-tables, update beliefs)
    """
    for t in range(T):
        # machine samples a goal from its current belief (first step: from the uniform prior, so this IS its "random goal")
        my_goal = sample_goal(belief, rng)                                   
        
        # machine plays the best action for THAT goal on its current tile
        a = rng.choice(b.best_actions(Q_by_goal[my_goal][t][s]))             
        
        # noisy world moves it
        s_next = b.sample_state(b.transition_probs(s, a), rng)            
        
        # human watches (tile, action) and emits an error signal (or not)
        error = human_error_signal(human_Q, t, s, a, rng)                
        
        # machine updates its belief from the signal
        belief = update_belief(belief, t, s_prev, a_prev, s, a, error, Q_by_goal) 
        
        steps.append({"t": t, "tile": s, "sampled_goal": my_goal, "action": a, "landed": s_next, "error": error})
        history.append(belief)
        s_prev = s  # remember this step's tile and action for the next update
        a_prev = a
        s = s_next
    print(steps)
    print(history)
    return steps, history

def main():
    run_game(3)
    print()

if __name__ == "__main__":
    main()
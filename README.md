# Acting while inferring intent: error-signal goal inference on a simulated prosthetic hand

AA228/CS238 (Decision Making under Uncertainty, Stanford) final project by Nesara Shree.

A prosthetic hand must choose a grip for a user whose intended grip is never stated. Its only
feedback is a noisy error-related potential (ErrP) when it does something unwanted. We model this
as a POMDP on a 5-level "hallway" (the hidden state is the user's goal grip; each error signal is
flipped with probability ε). A count-based sufficient statistic of the belief gives the **exact
Bayes-optimal policy** (T ≤ 20), against which we measure Thompson sampling, QMDP, belief-state
lookahead and Q-learning. We test robustness to published asymmetric ErrP decoding rates, an unknown ε
and a drifting goal, and run the machine on a MuJoCo model of the PSYONIC Ability Hand, where a
blocking object exposes a failure of action-based feedback that touch sensing fixes.

| Free space, goal 75% | Bar, goal 100%, grip read from angle | Bar, goal 100%, force-aware readout |
|---|---|---|
| ![free](media/hand_free_goal75.gif) | ![bar](media/hand_bar_goal100.gif) | ![force](media/hand_bar_goal100_force.gif) |

Right panel: the machine's belief over the person's goal grip (blue = true goal, hidden from the
machine). With the bar and an angle readout, the machine becomes certain the person wants 100%, but the
hand never gets past 75%, and the person, who judges the *action* ("close more" is right), never
objects. Counting a grip as 100% once the touch sensors read > 35 N restores the missing outcome.

## Main results

| regret (2000 games, ± 95% CI) | ε = 0.2, T = 20 | ε = 0.3, T = 20 | ε = 0.3, T = 40 (guess correct) |
|---|---|---|---|
| Thompson sampling (BCR) | 72.0 ± 2.0 | 119.4 ± 2.1 | 163.6 ± 4.3 (94.2%) |
| QMDP | 57.1 ± 2.4 | 91.8 ± 3.0 | 137.6 ± 5.7 (86.1%) |
| 2-step belief-state lookahead | 51.5 ± 2.1 | 84.3 ± 2.9 | **112.5 ± 4.8** (93.8%) |
| **exact Bayes-optimal** | **48.7** | **83.5** | (intractable) |

- Exact optimum: the belief is b(g) ∝ r^m_g with r = ε/(1−ε) and m_g the number of signals that
  contradicted goal g, so the belief MDP is finite (5.7M states at T = 20, ~1.5 min). Thompson sampling
  is 30–43% above optimal, QMDP 5–17%, 2-step lookahead within 6%.
- Q-learning on the belief MDP (ε = 0.3) reaches the optimum: tabular on counts, T = 10, 52.0 ± 1.4 vs
  51.4 optimal after 5·10⁵ episodes; linear belief features, T = 20, 85.5 ± 2.8 vs 83.5 after 2·10⁵.
- Published asymmetric ErrP rates (miss 0.242, false alarm 0.368; Chavarriaga & Millán 2010): same
  ranking; modeling the asymmetry helps Thompson most (186 → 169 at T = 40).
- QMDP beats Thompson sampling on reward, but Thompson identifies the goal better. Lookahead gets both,
  and its advantage grows with noise and horizon.
- Unknown ε: joint inference recovers ε (0.29 for a true 0.3). Wrongly assuming a low ε barely changes
  reward but makes the belief confidently wrong (log loss 1.00 vs 0.62).
- Drifting goal (ρ = 0.05): a drift-aware filter raises tracking from 67% to 83% and cuts QMDP's gap to
  the oracle from 138 to 90. Thompson sampling gets the tracking but not the reward.
- Hand: planning with the measured transition table instead of the assumed slip model changes nothing
  significant. With a bar blocking the fingers, goal-100% games end with the right guess in every game
  and the hand never at the goal: action-judging error signals cannot report a failed outcome. A
  force-aware readout (touch force > 35 N = 100% grip) makes the bar table equal the free table, and
  all 30 closed-loop bar games end at the goal.

## Layout

```
hallway/            the POMDP and the machine
  model.py          5 tiles, LEFT/STAY/RIGHT, slip model, reward, backward induction -> Q[g,t,s,a]
  belief.py         simulated person, Bayes filters (known eps, joint (g, eps), goal drift)
  policies.py       oracle, Thompson sampling (BCR), QMDP, d-step lookahead, ignore-the-person
  optimal.py        exact Bayes-optimal policy on the count sufficient statistic
  game.py           one game / many games with common random numbers
experiments/
  run_experiments.py  every hallway number in the paper -> results/*.json
  policy_analysis.py  where each policy departs from the exact optimum -> results/policy_analysis.json
  rl.py             Q-learning (tabular on counts, linear belief features) -> results/rl.json
hand/               the MuJoCo Ability Hand in the loop
  hand_sim.py       grip levels <-> joint angles, angle or force-aware readout, closed-loop game
  measure_transitions.py  the hand's transition table P(s'|s,a) -> data/hand_transitions.json
  closed_loop_eval.py     closed-loop games for every goal, free space and bar
  record.py         GIFs (media/) and still frames for the paper's filmstrips
figures/make_figures.py   the paper's figures (PDF) from results/, written to paper/figures/
prototype/          the original thesis prototype (hallway_dp.py, hallway_BCR.py, visualizer)
tests/              sanity checks (model matches the prototype, filters, lookahead bound)
third_party/psyonic/  the parts of PSYONIC's Ability Hand API and MuJoCo model we use (MIT)
```

## Reproduce

Python 3.10+.

```bash
pip install -r requirements.txt
python3 tests/test_hallway.py                 # sanity checks
python3 experiments/run_experiments.py        # all hallway experiments, ~20 min -> results/
python3 experiments/run_experiments.py optimal  # just one: optimal | noise | asym | core | eps | drift | hand
python3 experiments/rl.py                     # Q-learning, ~3 min -> results/rl.json
python3 experiments/policy_analysis.py        # policies scored against the exact optimum, ~5 min
python3 hand/measure_transitions.py           # hand transition tables -> data/
python3 hand/closed_loop_eval.py              # closed-loop MuJoCo games -> results/
python3 hand/record.py --scene free --goal 3  # media/hand_free_goal75.gif + frames
python3 hand/record.py --scene bar  --goal 4  # media/hand_bar_goal100.gif + frames
python3 hand/record.py --scene bar  --goal 4 --readout force  # media/hand_bar_goal100_force.gif
python3 figures/make_figures.py               # paper/figures/*.pdf
```

All experiments use 2000 games per setting, seed 0, and the same (goal, start, slip, flip)
random numbers for every method, and report 95% confidence intervals. The hand experiments in the
paper's model-mismatch study use the measured table in `data/hand_transitions.json`, so they run
without MuJoCo.

## Relationship to other work

This builds on my honors-thesis prototype (Neural Interaction Lab, Prof. Todd Coleman), which
implemented the hallway and Thompson sampling (`prototype/`). QMDP, lookahead, the exact optimum,
Q-learning, the asymmetric-noise, unknown-ε and drifting-goal extensions, and the hand application
were done for AA228.

## Credits

- PSYONIC Ability Hand API and MuJoCo model: https://github.com/psyonicinc/ability-hand-api (MIT),
  vendored in `third_party/psyonic/` with the changes listed in its `NOTICE.md`.
- MuJoCo (Todorov et al., 2012).
- AI assistance: Claude (Anthropic) was used to write and debug code in this repository and to
  draft the paper; see the paper's disclosure section.

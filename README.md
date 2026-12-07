# Acting while inferring intent: error-signal goal inference on a simulated prosthetic hand

AA228/CS238 (Decision Making under Uncertainty, Stanford) final project by Nesara Shree.

A prosthetic hand must choose a grip for a user whose intended grip is never stated. Its only
feedback is a noisy error-related potential (ErrP) when it does something unwanted. We model this
as a POMDP on a 5-level "hallway" (the hidden state is the user's goal grip; each error signal is
flipped with probability ε), compare Thompson sampling, QMDP, belief-state lookahead and an oracle,
extend the model to an unknown ε and a drifting goal, and run the machine on a MuJoCo model of the
PSYONIC Ability Hand.

| Free space, person wants 75% grip | A bar blocks the fingers, person wants 100% grip |
|---|---|
| ![free](media/hand_free_goal75.gif) | ![bar](media/hand_bar_goal100.gif) |

Right panel: the machine's belief over the person's goal grip (blue = true goal, hidden from the
machine). With the bar the machine becomes certain the person wants 100%, but the hand can never
get past 75%, and the person, who judges the *action* ("close more" is right), never objects.

## Main results

| (ε = 0.3, T = 40, 2000 games) | regret | final guess correct |
|---|---|---|
| Thompson sampling (BCR) | 163.6 ± 4.3 | 94.2% |
| QMDP | 137.6 ± 5.7 | 86.1% |
| 2-step belief-state lookahead | **112.5 ± 4.8** | 93.8% |

- QMDP beats Thompson sampling on reward, but Thompson identifies the goal better. Lookahead gets both,
  and its advantage grows with noise and horizon.
- Unknown ε: joint inference recovers ε (0.29 for a true 0.3). Wrongly assuming a low ε barely changes
  reward but makes the belief confidently wrong (log loss 1.00 vs 0.62).
- Drifting goal (ρ = 0.05): a drift-aware filter raises tracking from 67% to 83% and cuts QMDP's gap to
  the oracle from 138 to 90. Thompson sampling gets the tracking but not the reward.
- Hand: planning with the measured transition table instead of the assumed slip model changes nothing
  significant. With a bar blocking the fingers, goal-100% games end with the right guess in every game
  and the hand never at the goal: action-judging error signals cannot report a failed outcome.

## Layout

```
hallway/            the POMDP and the machine
  model.py          5 tiles, LEFT/STAY/RIGHT, slip model, reward, backward induction -> Q[g,t,s,a]
  belief.py         simulated person, Bayes filters (known eps, joint (g, eps), goal drift)
  policies.py       oracle, Thompson sampling (BCR), QMDP, d-step lookahead, ignore-the-person
  game.py           one game / many games with common random numbers
experiments/
  run_experiments.py  every number in the paper -> results/*.json
hand/               the MuJoCo Ability Hand in the loop
  hand_sim.py       grip levels <-> joint angles, closed-loop game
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
python3 experiments/run_experiments.py        # hallway experiments, ~15 min -> results/
python3 hand/measure_transitions.py           # hand transition tables -> data/
python3 hand/closed_loop_eval.py              # closed-loop MuJoCo games -> results/
python3 hand/record.py --scene free --goal 3  # media/hand_free_goal75.gif + frames
python3 hand/record.py --scene bar  --goal 4  # media/hand_bar_goal100.gif + frames
python3 figures/make_figures.py               # paper/figures/*.pdf
```

All experiments use 2000 games per setting, seed 0, and the same (goal, start, slip, flip)
random numbers for every method, and report 95% confidence intervals. The hand experiments in the
paper's model-mismatch study use the measured table in `data/hand_transitions.json`, so they run
without MuJoCo.

## Relationship to other work

This builds on my honors-thesis prototype (Neural Interaction Lab, Prof. Todd Coleman), which
implemented the hallway and Thompson sampling (`prototype/`). QMDP, lookahead, the unknown-ε and
drifting-goal extensions, and the hand application were done for AA228.

## Credits

- PSYONIC Ability Hand API and MuJoCo model: https://github.com/psyonicinc/ability-hand-api (MIT),
  vendored in `third_party/psyonic/` with the changes listed in its `NOTICE.md`.
- MuJoCo (Todorov et al., 2012).
- AI assistance: Claude (Anthropic) was used to write and debug code in this repository and to
  draft the paper; see the paper's disclosure section.

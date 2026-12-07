import importlib
import random

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle

MODULE = "hallway_BCR"  # must match the file name exactly, including capitals

HUMAN_GOAL = 3   # the HUMAN's hidden goal (the machine is not told)
START = 0        # tile the machine starts on
T = 20           # number of steps in the game
SEED = 1         # change this to get different luck
MS_PER_STEP = 900

m = importlib.import_module(MODULE)
b = m.b   

# run the game: the machine acts, the human reacts, the machine updates its belief
rng = random.Random(SEED)
Q_by_goal = b.solve_all_candidates(T)
steps, history = m.run_game(HUMAN_GOAL, T, START, rng, Q_by_goal)   # history[k] = belief after k steps
positions = [START] + [st["landed"] for st in steps]

# plots
fig, (ax_hall, ax_bel) = plt.subplots(2, 1, figsize=(7, 6.5), gridspec_kw={"height_ratios": [1, 2]})

for tile in b.states:
    ax_hall.add_patch(Rectangle((tile - 0.45, -0.45), 0.9, 0.9, fill=False, linewidth=1.5))
    ax_hall.text(tile, -0.32, str(tile), ha="center", va="center", fontsize=10)
# star marks the human's goal (the VIEWER knows it, the machine does not!)
ax_hall.plot([HUMAN_GOAL], [0.62], marker="*", markersize=16, color="gold", markeredgecolor="black")
ax_hall.text(HUMAN_GOAL, 0.9, "human's goal", ha="center", va="bottom", fontsize=8)
(machine,) = ax_hall.plot([START], [0.05], "o", markersize=26, color="tab:blue")
alarm = ax_hall.text(START, 0.05, "", ha="center", va="center", fontsize=16, fontweight="bold", color="white")
ax_hall.set_xlim(-0.6, b.N_STATES - 0.4)
ax_hall.set_ylim(-0.6, 1.2)
ax_hall.set_aspect("equal")
ax_hall.axis("off")
hall_title = ax_hall.set_title("")

bars = ax_bel.bar(b.states, [1 / b.N_STATES] * b.N_STATES, color="tab:gray")
labels = [ax_bel.text(g, 0.0, "", ha="center", va="bottom") for g in b.states]
ax_bel.set_ylim(0, 1.1)
ax_bel.set_xticks(b.states)
ax_bel.set_xticklabels([f"human goal {g}" for g in b.states])
ax_bel.set_ylabel("machine's belief")


def draw_frame(k):
    machine.set_data([positions[k]], [0.05])
    alarm.set_position((positions[k], 0.05))
    if k == 0:
        machine.set_color("tab:blue")
        alarm.set_text("")
        hall_title.set_text("Before any moves: machine has no idea what the human wants")
        hall_title.set_color("black")
    else:
        st = steps[k - 1]
        glitch = "  (glitch!)" if b.clamp(st["tile"] + st["action"]) != st["landed"] else ""
        verdict = "human: ERROR!" if st["error"] else "human: no error"
        hall_title.set_text(f"Step {k} of {T}: machine tried goal {st['sampled_goal']}, "
                            f"chose {b.ACTION_NAMES[st['action']]} on tile {st['tile']}, landed on {st['landed']}{glitch}\n{verdict}")
        hall_title.set_color("tab:red" if st["error"] else "black")
        machine.set_color("tab:red" if st["error"] else "tab:blue")
        alarm.set_text("!" if st["error"] else "")
    belief = history[k]
    for g in b.states:
        bars[g].set_height(belief[g])
        bars[g].set_color("tab:gray")
        labels[g].set_position((g, belief[g] + 0.01))
        labels[g].set_text(f"{belief[g]:.2f}")
    if k == T:
        guess = max(belief, key=belief.get)
        bars[HUMAN_GOAL].set_color("tab:green")
        hall_title.set_text(f"Done!!!! :D Human's goal was tile {HUMAN_GOAL}; machine's best guess: tile {guess}")
        hall_title.set_color("black")
        machine.set_color("tab:blue")
        alarm.set_text("")
    return []


if __name__ == "__main__":
    anim = FuncAnimation(fig, draw_frame, frames=T + 1, interval=MS_PER_STEP, repeat=False, blit=False)
    plt.tight_layout()
    plt.show()
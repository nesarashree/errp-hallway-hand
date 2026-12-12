"""makes all the paper figures from results/*.json and media/frames/.
saves pdf + png into figures/plots/.

    python3 figures/make_figures.py
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "figures", "plots")
os.makedirs(OUT, exist_ok=True)

# colors picked to be colorblind safe, text stays neutral
BLUE, ORANGE, AQUA, YELLOW, GRAY, INK = "#257de0", "#f47230", "#00b894", "#f2a600", "#666666", "#191919"
STYLE = {"thompson": dict(color=BLUE, marker="o", label="Thompson (BCR)"),
         "qmdp": dict(color=ORANGE, marker="s", label="QMDP"),
         "lookahead2": dict(color=AQUA, marker="D", label="2-step lookahead"),
         "ignore": dict(color=GRAY, marker="^", ls=":", label="ignore person")}

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.labelcolor": INK, "xtick.color": GRAY,
                     "ytick.color": GRAY, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "lines.linewidth": 1.6, "lines.markersize": 4, "legend.frameon": False, "pdf.fonttype": 42})


def save(fig, stem):
    fig.savefig(os.path.join(OUT, stem + ".pdf"))
    fig.savefig(os.path.join(OUT, stem + ".png"), dpi=200)


def load(name):
    return json.load(open(os.path.join(RES, name)))


def band(ax, xs, rows, key, m):
    mean, ci = [r[key][0] for r in rows], [r[key][1] for r in rows]
    st = STYLE[m]
    ax.plot(xs, mean, color=st["color"], marker=st["marker"], ls=st.get("ls", "-"), label=st["label"])
    ax.fill_between(xs, [a - c for a, c in zip(mean, ci)], [a + c for a, c in zip(mean, ci)],
                    color=st["color"], alpha=0.15, lw=0)


def log_axis(ax):
    ax.set_yscale("log")
    ax.set_yticks([10, 20, 50, 100, 200, 400], ["10", "20", "50", "100", "200", "400"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def fig_regret():
    r = load("core.json")
    Ts, E = [5, 10, 20, 40], [0.0, 0.05, 0.1, 0.2, 0.3]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45), constrained_layout=True)
    for ax, eps, lab in zip(axes[:2], ("0.05", "0.3"), ("a", "b")):
        for m in STYLE:
            band(ax, Ts, [r["T_sweep"][eps][str(T)][m] for T in Ts], "regret", m)
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ts, [str(t) for t in Ts])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("horizon T")
        ax.set_title(f"({lab}) regret vs. T, ε = {eps}", fontsize=8, loc="left")
    hn = load("high_noise.json")
    E = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.45]
    sweep = {e: (hn["policies"].get(str(e)) or r["eps_sweep"][str(e)]) for e in E}
    for m in STYLE:
        band(axes[2], E, [sweep[e][m] for e in E], "regret", m)
    try:
        ex = load("optimal.json")["exact"]
        for ax, eps in zip(axes[:2], ("0.05", "0.3")):
            pts = [(T, ex[f"{T}|{eps}"]["regret"]) for T in (5, 10, 20) if f"{T}|{eps}" in ex]
            ax.plot(*zip(*pts), color=INK, marker="*", ms=7, ls="none", label="Bayes-optimal (exact)")
        ex.update({f"20|{e}": v for e, v in hn["exact"].items()})
        pts = [(e, ex[f"20|{e}"]["regret"]) for e in E if f"20|{e}" in ex]
        axes[2].plot(*zip(*pts), color=INK, marker="*", ms=7, ls="none")
    except FileNotFoundError:
        pass
    axes[2].set_xlabel("signal flip rate ε")
    axes[2].set_title("(c) regret vs. ε, T = 20", fontsize=8, loc="left")
    for ax in axes:
        log_axis(ax)
    axes[0].set_ylabel("regret (log scale)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5, fontsize=7, frameon=False)
    save(fig, "regret")
    plt.close(fig)


def fig_drift():
    r = load("drift.json")
    rhos = [0.0, 0.02, 0.05, 0.1]
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.45), constrained_layout=True)
    for m, col, mk in (("qmdp", ORANGE, "s"), ("thompson", BLUE, "o")):
        for aware, ls in (("fixed_goal", ":"), ("drift_aware", "-")):
            key = f"{aware}|{m}"
            lab = f"{'QMDP' if m == 'qmdp' else 'Thompson'}, {'drift-aware' if aware == 'drift_aware' else 'fixed-goal'} filter"
            axes[0].plot(rhos, [100 * r[str(x)][key]["tracking"][0] for x in rhos], color=col, marker=mk, ls=ls, label=lab)
            gap = [r[str(x)]["oracle"]["return"][0] - r[str(x)][key]["return"][0] for x in rhos]
            axes[1].plot(rhos, gap, color=col, marker=mk, ls=ls)
    axes[0].set_ylabel("steps tracking goal (%)")
    axes[1].set_ylabel("return gap to oracle")
    for ax, t in zip(axes, ("(a) tracking", "(b) cost")):
        ax.set_xlabel("goal drift ρ")
        ax.set_title(t, fontsize=8, loc="left")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=6)
    save(fig, "drift")
    plt.close(fig)


def fig_hand_mismatch():
    r = load("hand_mismatch.json")
    fig, ax = plt.subplots(figsize=(3.4, 2.2), constrained_layout=True)
    w = 0.2
    series = [("hand_free|0.05|measured|qmdp", BLUE, "free space", None),
              ("hand_bar|0.05|assumed|qmdp", ORANGE, "bar, angle, assumed model", None),
              ("hand_bar|0.05|measured|qmdp", AQUA, "bar, angle, measured model", "//"),
              ("hand_bar_force|0.05|measured|qmdp", YELLOW, "bar, force-aware", None)]
    for k, (key, col, lab, hatch) in enumerate(series):
        on = [100 * r[key]["by_goal"][str(g)]["on_goal"][0] for g in range(5)]
        ci = [100 * r[key]["by_goal"][str(g)]["on_goal"][1] for g in range(5)]
        ax.bar([g + (k - 1.5) * w for g in range(5)], on, w - 0.03, yerr=ci, color=col, hatch=hatch,
               edgecolor="white", linewidth=0, label=lab, error_kw=dict(lw=0.8, ecolor="#444"))
    ax.text(4 - 0.5 * w, 3, "0", ha="center", fontsize=6)
    ax.text(4 + 0.5 * w, 3, "0", ha="center", fontsize=6)
    ax.set_xticks(range(5), [f"{25 * g}%" for g in range(5)])
    ax.set_xlabel("person's goal grip")
    ax.set_ylabel("steps at goal grip (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=2, fontsize=6)
    save(fig, "hand_mismatch")
    plt.close(fig)


def fig_stuck():
    r = load("hand_bar_goal100.json")
    T, g = len(r["steps"]), r["goal"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.4, 2.6), sharex=True, constrained_layout=True,
                                 gridspec_kw={"height_ratios": [1.2, 1]})
    a1.plot(range(T + 1), [b[g] for b in r["beliefs"]], color=BLUE, marker="o", label="belief: 100% (true goal)")
    a1.plot(range(T + 1), [b[g - 1] for b in r["beliefs"]], color=ORANGE, marker="s", label="belief: 75%")
    a1.set_ylim(0, 1.05)
    a1.set_ylabel("belief")
    a1.legend(fontsize=6.5, loc="center right")
    a2.step(range(T + 1), [25 * s for s in r["tiles"]], where="post", color=INK, label="measured grip")
    a2.axhline(25 * g, color=GRAY, ls="--", lw=1.2, label="goal grip")
    errs = [st["t"] + 1 for st in r["steps"] if st["error"]]
    a2.plot(errs, [25 * r["tiles"][k] for k in errs], "x", color="#ec4647", ms=6, mew=1.6, label="error signal")
    a2.set_ylim(-5, 110)
    a2.set_yticks([0, 25, 50, 75, 100])
    a2.set_ylabel("grip (%)")
    a2.set_xlabel("step t")
    a2.legend(fontsize=6, loc="lower right")
    save(fig, "stuck_game")
    plt.close(fig)


def fig_rl():
    r = load("rl.json")
    core = load("core.json")["T_sweep"]["0.3"]
    ex = load("optimal.json")["exact"]
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.5), constrained_layout=True)
    for ax, key, T, title in ((axes[0], "tabular_T10", 10, "(a) table, T = 10"),
                              (axes[1], "linear_T20", 20, "(b) linear, T = 20")):
        c = r[key]
        xs, ys, ci = [p["episodes"] for p in c], [p["regret"][0] for p in c], [p["regret"][1] for p in c]
        ax.errorbar(xs, ys, yerr=ci, color=INK, marker="o", ms=3.5, lw=1.4, capsize=2, label="Q-learning")
        refs = [("thompson", BLUE, "Thompson"), ("qmdp", ORANGE, "QMDP"), ("lookahead2", AQUA, "2-step lookahead")]
        for m, col, lab in refs:
            ax.axhline(core[str(T)][m]["regret"][0], color=col, lw=1.1, ls="--", label=lab)
        ax.axhline(ex[f"{T}|0.3"]["regret"], color=INK, lw=1.1, ls=":", label="Bayes-optimal")
        ax.set_xscale("log")
        ax.set_xlabel("training episodes")
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_xticks([1e3, 1e4, 1e5])
    axes[0].set_ylabel("regret (ε = 0.3)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=6.5, frameon=False)
    save(fig, "rl")
    plt.close(fig)


def fig_filmstrip(tag, steps, path, crop=(100, 20, 400, 370)):
    """row of MuJoCo stills from a recorded game, captioned w/ grip and belief."""
    r = load(f"{tag}.json")
    g = r["goal"]
    fig, axes = plt.subplots(1, len(steps), figsize=(7.0, 1.7), constrained_layout=True)
    for ax, k in zip(axes, steps):
        img = Image.open(os.path.join(ROOT, "media", "frames", tag, f"step{k:02d}.png")).crop(crop)
        ax.imshow(img)
        ax.set_axis_off()
        st = r["steps"][k - 1] if k else None
        act = "" if st is None else {-1: "open more", 0: "hold", 1: "close more"}[st["action"]]
        blocked = st is not None and max(0, min(4, st["tile"] + st["action"])) != st["landed"]
        head = f"t = {k}" + (f": {act}" if act else ": start")
        ax.set_title(head + (" (blocked)" if blocked else "") +
                     f"\ngrip {25 * r['tiles'][k]}%,  b(goal) = {r['beliefs'][k][g]:.2f}"
                     + (f"\ntouch force {st['touch_force']:.0f} N" if st is not None and r.get("readout") == "force" else ""),
                     fontsize=6.5, color=INK)
    fig.savefig(path, dpi=300)
    fig.savefig(path.replace(".pdf", ".png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig_regret, fig_drift, fig_hand_mismatch, fig_stuck, fig_rl):
        try:
            f()
            print("drew", f.__name__)
        except FileNotFoundError as e:
            print("skipped", f.__name__, "(missing", os.path.basename(e.filename) + ")")
    if not os.path.isdir(os.path.join(ROOT, "media", "frames")):
        print("skipped filmstrips (run hand/record.py first to make media/frames/)")
        raise SystemExit
    fig_filmstrip("hand_bar_goal100", [0, 2, 4, 9, 20], os.path.join(OUT, "filmstrip_bar.pdf"))
    fig_filmstrip("hand_free_goal75", [0, 2, 4, 6, 20], os.path.join(OUT, "filmstrip_free.pdf"))
    if os.path.exists(os.path.join(RES, "hand_bar_goal100_force.json")):
        fig_filmstrip("hand_bar_goal100_force", [0, 4, 5, 8, 20], os.path.join(OUT, "filmstrip_bar_force.pdf"))
    print("drew filmstrips")

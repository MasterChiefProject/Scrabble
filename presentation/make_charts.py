"""Charts for the Corvid presentation. Numbers are copied from the run's result files
(runs/tdxwin-20261127-170251/*.jsonl, results/, docs/RACKZERO_REPORT.md, README.md).

    python presentation/make_charts.py   -> presentation/charts/*.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "charts"
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b3b3b3"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 15, "axes.titlesize": 20,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 14,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 1, "axes.axisbelow": True, "figure.facecolor": "white",
    "axes.facecolor": "white", "legend.frameon": False,
})


def wilson(p, n):
    z = 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def save(fig, name, note=None):
    if note:
        fig.text(0.01, -0.035, note, fontsize=11, color=INK2, ha="left", va="top", wrap=True)
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fifty(ax, horizontal=False):
    (ax.axvline if horizontal else ax.axhline)(50, color=INK2, lw=1.2, ls="--", zorder=1)


# 1. AlphaZero-style vs TD(lambda), both from scratch, same baselines ----------------
def alphazero_vs_td():
    opps = ["Greedy", "Heuristic", "Quackle static"]
    az = [32.3, 33.0, 24.0]        # AlphaZero self-play from scratch, iteration 20 (200 games each)
    td = [66.0, 61.5, 50.5]        # Corvid TD(lambda), iteration 25 (200 games each)
    x = np.arange(len(opps))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11, 6))
    for off, vals, col, lab in ((-w / 2 - 0.01, az, ORANGE, "AlphaZero-style (PUCT search), iter. 20"),
                                (w / 2 + 0.01, td, BLUE, "TD(λ), iter. 25")):
        lo_hi = np.array([wilson(v / 100, 200) for v in vals]) * 100
        err = [np.array(vals) - lo_hi[:, 0], lo_hi[:, 1] - np.array(vals)]
        ax.bar(x + off, vals, w, color=col, label=lab, zorder=2)
        ax.errorbar(x + off, vals, yerr=err, fmt="none", ecolor=INK2, lw=1.2, capsize=4, zorder=3)
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + 8.5, f"{v:.0f}%", ha="center", fontsize=14, color=INK)
    fifty(ax)
    ax.set_xticks(x, opps)
    ax.set_ylim(0, 95)
    ax.set_ylabel("Win rate (%)")
    ax.legend(loc="upper left", ncol=2)
    ax.set_title("From scratch, TD(λ) learned what AlphaZero-style self-play did not")
    save(fig, "01_alphazero_vs_td.png",
         "200 seat-swapped games per bar, 95% intervals. AlphaZero-style run: laptop pipeline, "
         "medium network (docs/RACKZERO_REPORT.md). TD(λ): tdxwin iteration 25.")


def alphazero_only():
    opps = ["Greedy", "Heuristic", "Quackle static"]
    az = [32.3, 33.0, 24.0]        # AlphaZero self-play from scratch, iteration 20 (200 games each)
    x = np.arange(len(opps))
    fig, ax = plt.subplots(figsize=(10, 6))
    lo_hi = np.array([wilson(v / 100, 200) for v in az]) * 100
    err = [np.array(az) - lo_hi[:, 0], lo_hi[:, 1] - np.array(az)]
    ax.bar(x, az, 0.5, color=ORANGE, zorder=2)
    ax.errorbar(x, az, yerr=err, fmt="none", ecolor=INK2, lw=1.2, capsize=4, zorder=3)
    for xi, v in zip(x, az):
        ax.text(xi, v + 8.5, f"{v:.0f}%", ha="center", fontsize=14, color=INK)
    fifty(ax)
    ax.set_xticks(x, opps)
    ax.set_ylim(0, 70)
    ax.set_ylabel("Win rate (%)")
    ax.set_title("AlphaZero-style self-play lost to every baseline")
    save(fig, "01b_alphazero_only.png",
         "AlphaZero-style run (PUCT search, iteration 20), 200 seat-swapped games per bar, 95% intervals. "
         "Laptop pipeline, medium network (docs/RACKZERO_REPORT.md).")


# 2. Learning curve vs Quackle ------------------------------------------------------
def learning_curve():
    its = np.arange(5, 105, 5)
    static = [44.8, 45.0, 48.5, 47.5, 50.5, 45.0, 48.0, 47.5, 49.5, 54.2, 52.7, 51.7, 49.7,
              52.0, 55.0, 52.5, 50.7, 50.2, 51.0, 49.5]
    champ = [42.0, 44.0, 50.5, 38.5, 49.0, 41.0, 39.5, 43.0, 43.0, 47.0, 46.0, 43.0, 48.0,
             50.0, 39.0, 49.0, 50.0, 44.0, 38.0, 45.5]
    fig, ax = plt.subplots(figsize=(12, 6.2))
    for vals, n, col, lab in ((static, 200, BLUE, "vs Quackle static (200 games)"),
                              (champ, 100, ORANGE, "vs Quackle championship, 20 s/turn (100 games)")):
        v = np.array(vals)
        ax.plot(its, v, color=col, lw=2, marker="o", ms=7, label=lab, zorder=3,
                markeredgecolor="white", markeredgewidth=1.5)
    ax.plot([0, 5], [0, 0], alpha=0)
    fifty(ax)
    ax.axvline(32.5, color=MUTED, lw=1, zorder=1)
    ax.text(33.5, 31.5, "self-play switches to\nmaximizing win chance", fontsize=12, color=INK2, va="bottom")
    ax.annotate("Final 1000-game test, iter. 50\n+ 1-tile solver: 49.1%", xy=(50, 49.1),
                xytext=(56, 33.5), fontsize=12, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    ax.scatter([50], [49.1], s=120, color=INK, marker="D", zorder=4)
    ax.set_xlim(0, 102)
    ax.set_ylim(30, 60)
    ax.set_xlabel("Training iteration (3,000 self-play games each)")
    ax.set_ylabel("Win rate (%)")
    ax.legend(loc="upper left")
    ax.set_title("Corvid reaches Quackle's level by iteration 15, then plateaus")
    save(fig, "02_learning_curve.png",
         "Moves chosen by expected spread. Per-point noise: about ±7 points (static) and ±10 (championship). ")


# 3. Corvid vs the repo's agents ----------------------------------------------------
def repo_agents():
    rows = [("Dynamic programming\n(3 moves deep)", 71.8, 200, "+61"),
            ("Greedy (highest score)", 66.0, 200, "+44"),
            ("Heuristic (score + leave rule)", 61.5, 200, "+20"),
            ("DQN (untrained net*)", 62.5, 40, "n/a")]
    fig, ax = plt.subplots(figsize=(11, 5.6))
    y = np.arange(len(rows))[::-1]
    for yi, (name, v, n, m) in zip(y, rows):
        lo, hi = np.array(wilson(v / 100, n)) * 100
        ax.barh(yi, v, 0.56, color=BLUE, zorder=2)
        ax.errorbar(v, yi, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK2, lw=1.2, capsize=4, zorder=3)
        label = f"{v:.0f}%" + (f"   margin {m} pts/game" if m != "n/a" else "   (40 games)")
        ax.text(hi + 1.2, yi, label, va="center", fontsize=13)
    fifty(ax, horizontal=True)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 112)
    ax.set_xlabel("Corvid's win rate (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Corvid beats every agent in the repo")
    save(fig, "03_repo_agents.png",
         "Corvid = tdxwin iteration 25; seat-swapped games, 95% intervals. *The trained DQN checkpoint is not on "
         "the training machine; the untrained net plays like greedy.")


# 4. Every agent against the same yardstick (Quackle static) -------------------------
def yardstick():
    rows = [("Corvid (iter. 50)", 54.2, 200, BLUE),
            ("Corvid (iter. 25)", 50.5, 200, BLUE),
            ("Greedy", 39.0, 100, MUTED),
            ("DQN, refit", 16.0, 100, MUTED),
            ("DQN, 2,000 games", 10.0, 100, MUTED)]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    y = np.arange(len(rows))[::-1]
    for yi, (name, v, n, col) in zip(y, rows):
        lo, hi = np.array(wilson(v / 100, n)) * 100
        ax.barh(yi, v, 0.56, color=col, zorder=2)
        ax.errorbar(v, yi, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK2, lw=1.2, capsize=4, zorder=3)
        ax.text(max(hi, 50) + 1.2, yi, f"{v:.0f}%", va="center", fontsize=13)
    fifty(ax, horizontal=True)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 70)
    ax.set_xlabel("Win rate vs Quackle's static player (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Against the same opponent, only Corvid gets to 50%")
    save(fig, "04_vs_quackle_static_all_agents.png",
         "Corvid: 200 games per bar. Greedy and DQN: 100 games each, from the DQN experiment in README.md "
         "(different harness, same opponent).")


# 4b. Repo baselines vs Quackle championship (results/baselines-vs-champ) -----------
def baselines_vs_champ():
    rows = [("Corvid + 1-tile solver", 49.1, 1000, "+7", BLUE),
            ("Corvid, network only", 43.1, 1000, "\u22125", BLUE),
            ("Heuristic (score + leave rule)", 34.0, 50, "\u221231", MUTED),
            ("Greedy (highest score)", 26.0, 50, "\u221249", MUTED),
            ("Dynamic programming", 22.0, 50, "\u221281", MUTED),
            ("DQN", 14.0, 50, "\u2212113", MUTED)]
    fig, ax = plt.subplots(figsize=(11, 5.6))
    y = np.arange(len(rows))[::-1]
    for yi, (name, v, n, m, col) in zip(y, rows):
        lo, hi = np.array(wilson(v / 100, n)) * 100
        ax.barh(yi, v, 0.56, color=col, zorder=2)
        ax.errorbar(v, yi, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK2, lw=1.2, capsize=4, zorder=3)
        ax.text(max(hi, 50) + 1.2, yi, f"{v:.0f}%   {m} pts/game", va="center", fontsize=13)
    fifty(ax, horizontal=True)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 78)
    ax.set_xlabel("Win rate vs Quackle championship, 20 s/turn (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Against championship Quackle, the repo's agents win 14\u201334%")
    save(fig, "04b_baselines_vs_championship.png",
         "Baselines: 50 seat-swapped games each, WOW24, 95% intervals (about \u00b112 points). Corvid = iteration 50: "
         "1,000 games each. The DQN was trained on the demo word list, not WOW24.")


# 5. Best model against championship engines -----------------------------------------
def engines(pending=()):  # pending = no result yet
    rows = [("Quackle static", 54.2, 200, "1-tile solver off"),
            ("Quackle championship\n(20 s/turn)", 49.1, 1000, ""),
            ("Macondo static", 47.1, 400, ""),
            ("Macondo static, + pegsim", 51.6, 400, ""),
            ("Macondo simming bot", 38.3, 400, ""),
            ("Macondo simming bot, + pegsim", 37.4, 400, ""),
            ("MAGPIE (10 s/turn)", 37.6, 400, ""),
            ("MAGPIE (10 s/turn), + pegsim", 35.0, 400, "")]
    fig, ax = plt.subplots(figsize=(11, 5.8))
    y = np.arange(len(rows) + len(pending))[::-1]
    for yi, (name, v, n, _) in zip(y, rows):
        lo, hi = np.array(wilson(v / 100, n)) * 100
        ax.plot([lo, hi], [yi, yi], color=BLUE, lw=3, solid_capstyle="round", zorder=2)
        ax.scatter([v], [yi], s=140, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
        ax.text(hi + 0.8, yi, f"{v:.1f}%  ({n} games)", va="center", fontsize=13)
    for yi, name in zip(y[len(rows):], pending):
        ax.text(30.5, yi, "running", va="center", fontsize=13, color=INK2, style="italic")
    fifty(ax, horizontal=True)
    ax.set_yticks(y, [r[0] for r in rows] + list(pending))
    ax.set_xlim(30, 66)
    ax.set_ylim(-0.6, len(y) - 0.4)
    ax.set_xlabel("Corvid's win rate (%), with 95% interval")
    ax.grid(axis="y", visible=False)
    ax.set_title("Even with Quackle; the full-simulation engines are clearly stronger")
    save(fig, "05_best_model_vs_engines.png",
         "Corvid iteration 50, moves by expected spread, exact 1-tile pre-endgame search and endgame playout "
         "(Quackle static row: network + endgame playout only).")


# 6. What the pre-endgame solver did ---------------------------------------------------
def search_ladder():
    rows = [("Network only", 43.1, "−5.3"), ("+ exact 1-tile solver", 49.1, "+7.0"),
            ("+ 1-tile solver + pegsim", 47.5, "+2.7")]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    x = np.arange(len(rows))
    for xi, (name, v, m) in zip(x, rows):
        lo, hi = np.array(wilson(v / 100, 1000)) * 100
        ax.bar(xi, v, 0.56, color=BLUE if xi else MUTED, zorder=2)
        ax.errorbar(xi, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK2, lw=1.2, capsize=4, zorder=3)
        ax.text(xi, hi + 1, f"{v:.1f}%\nmargin {m}", ha="center", fontsize=13)
    fifty(ax)
    ax.set_xticks(x, [r[0] for r in rows])
    ax.set_ylim(0, 62)
    ax.set_ylabel("Win rate vs Quackle championship (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Search in the last few tiles closed most of the gap")
    save(fig, "06_preendgame_search.png",
         "Iteration 50, the same 1,000 deals for each bar, 95% intervals.")


# 7. Where Corvid loses: cost by game phase ------------------------------------------
def phase_gap():
    phases = ["Opening\n(60+ in bag)", "Middle\n(20–59)", "Late\n(7–19)", "Pre-endgame\n(1–6)", "Endgame\n(0)"]
    cost = [0.25, 0.25, -0.19, 5.6, 0.9]
    share = ["~12%", "~13%", "—", "~55%", "~20%"]
    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(phases))
    cols = [MUTED, MUTED, AQUA, ORANGE, MUTED]
    ax.bar(x, cost, 0.56, color=cols, zorder=2)
    for xi, c, s in zip(x, cost, share):
        txt = f"{c:+.2f}%" if abs(c) < 1 else f"{c:+.1f}%"
        if s != "—":
            txt += f"\n{s} of loss"
        else:
            txt += "\n(we are better)"
        ax.text(xi, max(c, 0) + 0.2, txt, ha="center", va="bottom", fontsize=12.5)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, phases)
    ax.set_ylim(-0.8, 7.6)
    ax.set_ylabel("Win chance lost per position (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Corvid loses in the pre-endgame, where it had no lookahead")
    save(fig, "07_phase_gap.png",
         "800 positions from iteration 25's games; Corvid's move vs Quackle championship's, both rolled out 16 times "
         "on the same tiles. Share weights each phase by how often it occurs.")


# 8. Style: Corvid vs Quackle championship, same positions ---------------------------
def style():
    feats = [("Exchanges", 1.2, 4.1, "%"), ("Duplicate letters kept", 0.25, 0.11, ""),
             ("S tiles played", 0.185, 0.154, ""), ("Points scored", 38.5, 35.3, ""),
             ("Tiles played", 4.55, 4.24, ""), ("Bingos", 16.2, 16.0, "%"),
             ("Blank played", 0.096, 0.094, "")]
    feats.sort(key=lambda f: np.log(f[1] / f[2]))
    fig, ax = plt.subplots(figsize=(11.5, 6))
    y = np.arange(len(feats))
    for yi, (name, ours, q, unit) in zip(y, feats):
        r = (ours / q - 1) * 100
        ax.barh(yi, r, 0.56, color=BLUE if r > 0 else ORANGE, zorder=2)
        fmt = (lambda v: f"{v:g}{unit}")
        txt = f"{fmt(ours)} vs {fmt(q)}"
        ax.text(r + 3 if r >= 0 else 3, yi, txt, va="center", ha="left", fontsize=12.5)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y, [f[0] for f in feats])
    ax.set_xlim(-110, 175)
    ax.set_xlabel("Corvid relative to Quackle championship, per move (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Corvid plays a faster, score-now game")
    save(fig, "08_style.png",
         "513 opening and middle-game positions, iteration 25 vs Quackle championship (20 s/turn) on the same "
         "positions. Labels: Corvid vs Quackle. A second Quackle call matched the first on every row.")


# 9. Size and experience -----------------------------------------------------------
def scale():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    data = [("Parameters", [("Corvid", 0.228), ("AlphaZero chess\n(approx.)", 23)], "millions"),
            ("Self-play games", [("Corvid", 0.15), ("AlphaZero chess\n(approx.)", 44)], "millions")]
    for ax, (title, rows, unit) in zip(axes, data):
        names = [r[0] for r in rows]
        vals = [r[1] for r in rows]
        ax.barh([1, 0], vals, 0.5, color=[BLUE, MUTED], zorder=2)
        ax.set_xscale("log")
        ax.set_yticks([1, 0], names)
        for yi, v in zip([1, 0], vals):
            ax.text(v * 1.15, yi, f"{v:g} M", va="center", fontsize=13)
        ax.set_xlim(0.05, 400)
        ax.set_title(title, fontsize=16)
        ax.set_xlabel(f"{unit} (log scale)")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Corvid is about 100× smaller and saw about 300× fewer games", x=0.01, ha="left",
                 fontsize=20, fontweight="bold")
    fig.tight_layout()
    save(fig, "09_scale.png",
         "Corvid: 226,693 parameters, 150,000 games to iteration 50 (35 h, one GPU). AlphaZero figures are "
         "approximate, from the published paper.")


# 9. Setup: architecture, state, heads, candidates, objective ----------------------
def architecture():
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 166)
    ax.set_ylim(0, 90)
    ax.axis("off")
    LIGHT = {BLUE: "#e4f0fc", ORANGE: "#fdebe1", AQUA: "#dcf5ef", VIOLET: "#ebe6fb", INK2: "#f2f2f2"}

    def box(x, y, w, h, title, body="", col=BLUE, size=13):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                                    fc=LIGHT[col], ec=col, lw=2))
        ty = y + h - 2.6 if body else y + h / 2
        ax.text(x + w / 2, ty, title, ha="center", va="center" if not body else "top",
                fontsize=size, fontweight="bold", color=INK)
        if body:
            ax.text(x + w / 2, y + h - 6.8, body, ha="center", va="top", fontsize=size - 2.5,
                    color=INK2, linespacing=1.35)

    def arrow(x0, y0, x1, y1, col=INK2):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8, mutation_scale=16,
                                    shrinkA=0, shrinkB=0))

    def label(x, y, text, col=INK2):
        ax.text(x, y, text, fontsize=12, fontweight="bold", color=col, ha="left", va="bottom")

    ax.text(0, 88, "How Corvid sees the game and picks a move", fontsize=22, fontweight="bold",
            va="top")
    ax.text(0, 83.2, "One small network (226,693 parameters, 0.9 MB) scores a shortlist of 32 legal moves",
            fontsize=14, color=INK2, va="top")

    # 1. State (what the player can see)
    label(0, 74.5, "1  WHAT IT SEES", BLUE)
    box(0, 58, 34, 16, "Board", "15×15 squares × 32 planes\nletters, blank, occupied,\npremium squares")
    box(0, 46, 34, 10, "Own rack", "count of each tile")
    box(0, 28, 34, 16, "Hidden tiles", "unseen-tile counts +\nbelief over opponent's rack\n(particle filter)")
    box(0, 16, 34, 10, "Game info", "scores, bag size, turns")

    # 2. Network
    label(42, 74.5, "2  NETWORK", VIOLET)
    box(42, 51, 34, 23, "ResNet trunk", "32 channels ×\n4 residual blocks\n\nreads the board,\nconditioned on the context", VIOLET)
    box(42, 23, 34, 22, "Context encoders", "small MLPs for rack,\nhidden-tile belief and\ngame info → added into\nthe trunk", VIOLET)
    arrow(34, 66.5, 42, 62.5)
    for y in (51, 36, 21):
        arrow(34, y, 42, 34)
    arrow(59, 45, 59, 51)

    # 3. Candidate moves
    label(0, 10.5, "3  CANDIDATE MOVES", ORANGE)
    box(0, 0, 34, 10, "C++ move generator", "every legal move", ORANGE, size=12)
    box(42, 0, 34, 15.5, "Shortlist: 32 moves", "16 highest-scoring +\n16 by score + simple leave rule\n(the only hand-written rule)", ORANGE, size=12)
    arrow(34, 5, 42, 5)

    # Per-move features
    box(84, 23, 30, 51, "Per-move view", "for each of the 32 moves:\n\nboard features pooled\nover the move's squares\n+\nmove features: score,\ntiles used, bingo,\ntiles kept, vowel balance\n+\nposition summary", INK2)
    arrow(76, 62.5, 84, 62.5)
    arrow(76, 34, 84, 40)
    arrow(76, 9, 99, 23)

    # 4. Heads
    label(122, 74.5, "4  OUTPUTS", AQUA)
    box(122, 63, 38, 11, "Q: expected final spread", "per move, in points", AQUA)
    box(122, 51, 38, 10, "Win probability", "per move", AQUA)
    box(122, 39, 38, 10, "Policy", "prior over the 32 moves", AQUA)
    box(122, 24, 38, 13, "Value + margin", "whole position: result,\nfinal spread", AQUA)
    for y in (68.5, 56, 44):
        arrow(114, 48.5, 122, y)
    arrow(114, 40, 122, 30.5)

    # Move choice
    box(84, 0, 76, 15.5, "Move choice: play the move with the highest Q",
        "endgame (empty bag): play out every candidate\noptional: exact 1-tile pre-endgame + pegsim", BLUE, size=13)
    ax.plot([160, 164, 164], [68.5, 68.5, 7.75], color=AQUA, lw=2, solid_capstyle="round")
    arrow(164, 7.75, 160, 7.75, AQUA)

    ax.text(0, -5.5, "Training (TD(λ), λ = 0.7, self-play): policy cross-entropy + value MSE + margin MSE + "
            "Q MSE on the move played + win BCE (Q and win targets are luck-adjusted TD(λ) returns).",
            fontsize=12.5, color=INK2, va="top")
    fig.savefig(OUT / "09b_architecture.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for f in (alphazero_vs_td, alphazero_only, architecture, learning_curve, repo_agents, yardstick, baselines_vs_champ, engines, search_ladder,
              phase_gap, style, scale):
        f()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))

"""Does our agent play a different *style* from Quackle? Move features on shared positions.

Positions come from the agent's own games (as in phase_gap.py: a random ply 0..--max-ply
of a game played by the agent). In each position four moves are recorded:
  ours    - the agent (Q root selection, as in evaluation)
  champA  - Quackle's championship player (Smart Bogowin, --quackle-seconds per turn)
  champB  - a second, independent championship call on the same position (its
            simulation is random), the noise floor: how much Quackle differs from itself
  static  - Quackle's static player (score + leave), a same-family weaker reference
Each move is described by interpretable features (score, tiles played, score rank, what
it keeps: blank, S, vowels, duplicates; premium squares used; exchanges; bingos).

  collect: python scripts/style_compare.py collect --checkpoint CK --output rows.jsonl
  analyse: python scripts/style_compare.py analyse rows.jsonl

The analysis reports (1) agreement rates, (2) paired mean feature differences against
champA for ours / champB / static with standard errors, and (3) a cross-validated
logistic classifier that, on positions where two players disagree, tries to tell which
move is whose from the feature difference alone (chance = 50%). "Different style" means:
ours-vs-champA differences that are large, consistent and classifiable, while
champB-vs-champA (Quackle vs itself) is not.
"""

from __future__ import annotations

import argparse
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import phase_gap as pg  # noqa: E402

VOWELS = (0, 4, 8, 14, 20)   # A E I O U in ALPHABET order
FEATURES = ["score", "score_rank", "tiles", "bingo", "exchange", "pass", "blank_played",
            "s_played", "tile_points_played", "leave_size", "leave_vowel_frac",
            "leave_dupes", "leave_blank", "leave_s", "premium_letter", "premium_word"]


def _features(obs, legal, move):
    from rackzero.game import POINTS, premium_multipliers, used_tiles
    lm, wm = premium_multipliers()
    scored = next(m for m in legal if m.move == move)
    places = sorted({float(m.score) for m in legal if m.move.kind == "place"}, reverse=True)
    used = used_tiles(obs, move) if move.kind != "pass" else np.zeros(27, dtype=np.int64)
    leave = np.asarray(obs["rack"]) - used
    f = {"score": float(scored.score),
         "score_rank": float(places.index(float(scored.score)) + 1) if move.kind == "place" else float("nan"),
         "tiles": float(used.sum()), "bingo": float(move.kind == "place" and used.sum() == 7),
         "exchange": float(move.kind == "exchange"), "pass": float(move.kind == "pass"),
         "blank_played": float(used[26]), "s_played": float(used[18]),
         "tile_points_played": float(used @ POINTS), "leave_size": float(leave.sum()),
         "leave_vowel_frac": float(sum(leave[i] for i in VOWELS) / leave[:26].sum())
         if leave[:26].sum() else float("nan"),
         "leave_dupes": float(np.maximum(leave[:26] - 1, 0).sum()),
         "leave_blank": float(leave[26]), "leave_s": float(leave[18]),
         "premium_letter": 0.0, "premium_word": 0.0}
    if move.kind == "place":
        from scrabble_gym.environment import DIRECTIONS
        dr, dc = DIRECTIONS[move.direction]
        for i in range(len(move.word)):
            r, c = move.row + dr * i, move.col + dc * i
            if not obs["board"][r, c]:
                f["premium_letter"] += float(lm[r, c] > 1)
                f["premium_word"] += float(wm[r, c] > 1)
    return f


def _key(move):
    return [move.kind, move.row, move.col, move.direction, move.word, list(move.blanks), move.exchange]


def _position(task):
    from rackzero.game import Game
    from rackzero.search import Search
    seed, max_ply = task
    rng = np.random.default_rng(seed)
    st = pg._STATE
    game = Game(st["words"], particles=st["search"].particles, rng=np.random.default_rng(seed + 1),
                movegen="fast")
    try:
        info = game.reset(seed=int(seed % 2**31))
        search = Search(st["simulator"], st["model"], st["search"], rng)
        for _ in range(int(rng.integers(0, max_ply + 1))):
            result = search.run(info, moves=game.legal_moves(), belief=game.belief)
            info, terminal, truncated = game.step(result.moves[int(result.selected)].move)
            if terminal or truncated:
                return None
        legal = game.legal_moves()
        if len(legal) < 2:
            return None
        obs = info.observation
        ours = search.run(info, moves=legal, belief=game.belief)
        moves = {"ours": ours.moves[int(ours.selected)].move,
                 "champA": legal[st["sim"].choose(obs, legal)].move,
                 "champB": legal[st["sim"].choose(obs, legal)].move,
                 "static": legal[st["static"].choose(obs, legal)].move}
        bag = int(obs["bag_size"])
        return {"seed": int(seed), "bag": bag, "phase": pg.phase_of(bag), "legal": len(legal),
                "moves": {k: _key(m) for k, m in moves.items()},
                "features": {k: _features(obs, legal, m) for k, m in moves.items()}}
    finally:
        game.close()


def collect(args):
    tasks = [(args.seed + 7919 * i, args.max_ply) for i in range(int(args.positions * 1.5) + 8)]
    pool = get_context("spawn").Pool(args.workers, pg._init,
                                     (args.checkpoint, args.quackle_seconds, args.prior_weight))
    n, started = 0, time.time()
    with open(args.output, "a", encoding="utf-8") as handle:
        for row in pool.imap_unordered(_position, tasks):
            if row is None:
                continue
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            n += 1
            if n % 50 == 0:
                print(f"{n} positions ({time.time() - started:.0f}s)", flush=True)
            if n >= args.positions:
                break
    print(f"collected {n} positions -> {args.output}", flush=True)
    for worker in pool._pool:
        worker.kill()
    os._exit(0)


def _mean_se(x):
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=np.float64)
    if len(x) < 2:
        return float("nan"), float("nan"), len(x)
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x))), len(x)


def _classifier(diffs, folds=5, seed=0):
    """Pairwise logistic classifier: d -> 1 (player X), -d -> 0. CV accuracy by position."""
    d = np.asarray(diffs, dtype=np.float64)
    d = np.where(np.isfinite(d), d, 0.0)
    if len(d) < 20:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(d)) % folds
    correct = []
    for k in range(folds):
        tr, te = d[fold != k], d[fold == k]
        scale = tr.std(axis=0) + 1e-9
        X = np.vstack([tr, -tr]) / scale
        y = np.r_[np.ones(len(tr)), np.zeros(len(tr))]
        w = np.zeros(X.shape[1])
        for _ in range(500):   # no intercept: symmetric by construction
            p = 1 / (1 + np.exp(-X @ w))
            w -= 0.1 * (X.T @ (p - y) / len(y) + 0.01 * w)
        Xt = np.vstack([te, -te]) / scale
        yt = np.r_[np.ones(len(te)), np.zeros(len(te))]
        correct.extend(((Xt @ w > 0) == (yt == 1)).tolist())
    acc = float(np.mean(correct))
    return acc, float(math.sqrt(acc * (1 - acc) / (len(correct) / 2)))


def analyse(args):
    rows = [json.loads(line) for line in open(args.rows, encoding="utf-8")]
    print(f"{len(rows)} positions\n")
    pairs = [("ours", "champA"), ("champB", "champA"), ("static", "champA"), ("ours", "static")]
    print("Agreement (same move), overall and by phase:")
    phases = [name for name, _, _ in pg.PHASES]
    print(f"{'pair':<18}{'all':>8}" + "".join(f"{p.split(' (')[0]:>13}" for p in phases))
    for a, b in pairs:
        line = f"{a + ' = ' + b:<18}"
        for subset in [rows] + [[r for r in rows if r["phase"] == p] for p in phases]:
            same = [r["moves"][a] == r["moves"][b] for r in subset]
            line += f"{(np.mean(same) if same else float('nan')):>8.2f}" if subset is rows else \
                    f"{(np.mean(same) if same else float('nan')):>13.2f}"
        print(line)
    print("\nPaired mean difference vs champA (all positions; ±1 SE; * = |z| >= 3):")
    print(f"{'feature':<20}{'champA mean':>12}" + "".join(f"{p + ' - champA':>24}" for p in ("ours", "champB", "static")))
    for feat in FEATURES:
        base = _mean_se([r["features"]["champA"][feat] for r in rows])[0]
        line = f"{feat:<20}{base:>12.3f}"
        for p in ("ours", "champB", "static"):
            m, se, _ = _mean_se([r["features"][p][feat] - r["features"]["champA"][feat] for r in rows])
            star = "*" if se and abs(m) >= 3 * se else " "
            line += f"{m:>+14.3f} ± {se:5.3f}{star}  "
        print(line)
    print("\nWho made this move? Cross-validated pairwise classifier on disagreeing positions"
          " (chance 0.50):")
    for a, b in pairs:
        diffs = [[r["features"][a][f] - r["features"][b][f] for f in FEATURES]
                 for r in rows if r["moves"][a] != r["moves"][b]]
        acc, se = _classifier(diffs)
        print(f"  {a:>6} vs {b:<7} n={len(diffs):4d}  accuracy {acc:.3f} ± {se:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--checkpoint", required=True)
    c.add_argument("--prior-weight", type=float, default=1.0)
    c.add_argument("--quackle-seconds", type=int, default=20)
    c.add_argument("--positions", type=int, default=800)
    c.add_argument("--max-ply", type=int, default=28)
    c.add_argument("--seed", type=int, default=90000)
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--output", required=True)
    a = sub.add_parser("analyse")
    a.add_argument("rows")
    args = parser.parse_args()
    collect(args) if args.cmd == "collect" else analyse(args)


if __name__ == "__main__":
    main()

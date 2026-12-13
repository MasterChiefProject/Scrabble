"""Repo baseline agents (greedy, heuristic, DP) vs Quackle's championship player.

Seat-swapped pairs on shared seeds; Quackle (Smart Bogowin) gets RACKZERO_QUACKLE_SECONDS
per turn (default 20). One JSON line per finished game.

  python scripts/baselines_vs_quackle.py --agent dp --first-pair 0 --pairs 9 --output g.jsonl
  python scripts/baselines_vs_quackle.py --summary results/baselines-vs-champ/*.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

SEED = 70000


def play(agent, seed, seat, words, quackle, choose):
    from rackzero.game import Game
    rng = np.random.default_rng(np.random.SeedSequence([seed, seat]))
    game = Game(words, movegen="fast")
    try:
        info = game.reset(seed=seed)
        for _ in range(200):
            moves = game.legal_moves()
            if int(info.observation["player"]) == seat:
                move = choose(agent, info, moves, rng)
            else:
                move = moves[quackle.choose(info.observation, moves)].move
            info, term, trunc = game.step(move)
            if term or trunc:
                break
        if not term:
            return None
        s = np.asarray(game.scores)
        return {"agent": agent, "seed": seed, "seat": seat, "score": float(s[seat]),
                "opp": float(s[1 - seat]), "margin": float(s[seat] - s[1 - seat])}
    finally:
        game.close()


def summary(paths):
    rows = [json.loads(l) for p in paths for l in open(p)]
    for agent in sorted({r["agent"] for r in rows}):
        rs = [r for r in rows if r["agent"] == agent]
        n = len(rs)
        w = sum(1.0 if r["margin"] > 0 else 0.5 if r["margin"] == 0 else 0.0 for r in rs) / n
        z = 1.96
        centre = (w + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(w * (1 - w) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        m = np.array([r["margin"] for r in rs])
        print(f"{agent:10s} vs quackle-sim  win {w:.3f} [{centre - half:.3f}, {centre + half:.3f}]  "
              f"margin {m.mean():+.1f} ± {1.96 * m.std(ddof=1) / math.sqrt(n):.1f}  "
              f"score {np.mean([r['score'] for r in rs]):.0f}-{np.mean([r['opp'] for r in rs]):.0f}  n={n}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agent", choices=("greedy", "heuristic", "dp", "dqn"))
    p.add_argument("--first-pair", type=int, default=0)
    p.add_argument("--pairs", type=int, default=25)
    p.add_argument("--output")
    p.add_argument("--summary", nargs="+")
    a = p.parse_args()
    if a.summary:
        return summary(a.summary)
    import baseline_agents
    from rackzero.quackle import QuackleEngine, sim_seconds_from_env
    from rackzero.training import lexicon_for_path
    words = lexicon_for_path("WOW24v3.zip").words
    quackle = QuackleEngine(words, sim_seconds=sim_seconds_from_env(20))
    try:
        with open(a.output, "a") as f:
            for k in range(a.first_pair, a.first_pair + a.pairs):
                for seat in (0, 1):
                    r = play(a.agent, SEED + k, seat, words, quackle, baseline_agents.choose)
                    if r is not None:
                        f.write(json.dumps(r) + "\n")
                        f.flush()
    finally:
        quackle.close()


if __name__ == "__main__":
    main()

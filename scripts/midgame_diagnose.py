"""Why do our mid-game moves differ from Quackle's championship player's?

Positions with at least 7 tiles in the bag come from self-play games of the agent.
At each one the agent (Q agent, as in evaluation) and Quackle's championship
player (--quackle-seconds per turn) pick a move. Where the picks differ, both are
valued by --samples rollouts on common sampled worlds, with Quackle's STATIC
player on both sides (as in phase_gap.py). Every pick is also described with
strategy features: points scored now, Quackle's leave value for the kept tiles,
exchange or not, tiles played, the leave's vowels / duplicates / blank / S,
triple-word squares left open, and, from the rollouts, the opponent's reply
score, our next-turn score and how often our next turn is a bingo.

  python scripts/midgame_diagnose.py --checkpoint PATH --positions 1000 --workers 16 \
      --output runs/midgame.jsonl
  python scripts/midgame_diagnose.py --report runs/midgame.jsonl
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ?"
VOWELS = [ALPHABET.index(v) for v in "AEIOU"]
TRIPLES = [(0, 0), (0, 7), (0, 14), (7, 0), (7, 14), (14, 0), (14, 7), (14, 14)]
_STATE = {}


def open_triples(board: np.ndarray) -> int:
    """Empty triple-word squares a word could reach: a tile within 7 squares on the
    same line with only empty squares between, or a tile on an adjacent parallel
    line within 6 squares (a parallel play along the edge)."""
    count = 0
    for r, c in TRIPLES:
        if board[r, c]:
            continue
        hit = False
        for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            for k in range(1, 8):
                rr, cc = r + k * dr, c + k * dc
                if not (0 <= rr < 15 and 0 <= cc < 15):
                    break
                if board[rr, cc]:
                    hit = True
                    break
            if hit:
                break
            # parallel line next to this one, in the direction of travel
            pr, pc = (r + dc, c + dr), (r - dc, c - dr)
            for br, bc in (pr, pc):
                for k in range(0, 7):
                    rr, cc = br + k * dr, bc + k * dc
                    if 0 <= rr < 15 and 0 <= cc < 15 and board[rr, cc]:
                        hit = True
                        break
                if hit:
                    break
            if hit:
                break
        count += hit
    return count


def describe(obs, move, score, leave_values):
    from rackzero.game import used_tiles
    from rackzero.quackle import move_key
    rack = np.asarray(obs["rack"], dtype=np.int64)
    used = used_tiles(obs, move)
    leave = rack - used
    board = obs["board"].copy()
    if move.kind == "place":
        dr, dc = (0, 1) if move.direction == 0 else (1, 0)
        for i, ch in enumerate(move.word):
            r, c = move.row + i * dr, move.col + i * dc
            if not board[r, c]:
                board[r, c] = ALPHABET.index(ch) + 1
    key = move_key(obs["board"], move)
    value = leave_values.get(key)
    return {"kind": move.kind, "score": int(score), "tiles": int(used.sum()),
            "leave_value": None if value is None else float(value - score),
            "leave_size": int(leave.sum()),
            "leave_vowels": int(leave[VOWELS].sum()),
            "leave_dups": int(np.maximum(leave[:26] - 1, 0).sum()),
            "keeps_blank": bool(leave[26] > 0), "keeps_s": bool(leave[18] > 0),
            "plays_blank": bool(used[26] > 0), "plays_s": bool(used[18] > 0),
            "open_triples_after": open_triples(board)}


def _init(checkpoint, seconds, prior_weight, raw=False):
    import torch
    torch.set_num_threads(1)
    from rackzero.checkpoints import checkpoint_config, load_checkpoint, model_from_checkpoint
    from rackzero.game import Simulator
    from rackzero.models.networks import NetworkEvaluator
    from rackzero.quackle import QuackleEngine
    from rackzero.search import SearchConfig
    from rackzero.training import lexicon_for
    ck = load_checkpoint(checkpoint)
    cfg = checkpoint_config(ck)
    words = lexicon_for(cfg).words
    search = replace(SearchConfig(**asdict(cfg.search)), root_selection="q",
                     q_prior_weight=prior_weight, root_noise_fraction=0.0)
    if raw:   # argmax of the policy prior (a network without a Q head, e.g. the warm start)
        search = replace(search, root_selection="puct", simulations=1)
    _STATE.update(model=NetworkEvaluator(model_from_checkpoint(ck, "best_model")).eval(),
                  cfg=cfg, search=search, words=words, simulator=Simulator(words),
                  sim=QuackleEngine(words, sim_seconds=seconds), static=QuackleEngine(words),
                  wide=QuackleEngine(words, top=1000))


def _rollout(world, root, move, seed, max_plies=80):
    """Final spread for root, plus the opponent's reply score, our next score and
    whether our next move is a bingo."""
    sim, static = _STATE["simulator"], _STATE["static"]
    rng = np.random.default_rng(seed)
    world = sim.step(world, move, rng)
    reply = ours = None
    bingo = False
    for ply in range(max_plies):
        if world.terminal:
            break
        obs = world.information().observation
        moves = sim.legal_moves(world, rng)
        chosen = moves[static.choose(obs, moves)]
        if ply == 0:
            reply = chosen.score
        elif ply == 1:
            ours = chosen.score
            bingo = chosen.move.kind == "place" and int(
                sum(1 for i, ch in enumerate(chosen.move.word)
                    if not obs["board"][chosen.move.row + i * (chosen.move.direction == 1),
                                        chosen.move.col + i * (chosen.move.direction == 0)])) == 7
        world = sim.step(world, chosen.move, rng)
    scores = world.observation["scores"]
    return float(scores[root] - scores[1 - root]), reply, ours, bingo


def _pick(result):
    if result.selected is not None:
        return int(result.selected)
    return int(np.argmax(result.policy))


def _position(task):
    from rackzero.game import Game
    from rackzero.quackle import move_key
    from rackzero.search import Search
    seed, max_ply, samples = task
    rng = np.random.default_rng(seed)
    st = _STATE
    game = Game(st["words"], particles=st["search"].particles, rng=np.random.default_rng(seed + 1),
                movegen="fast")
    try:
        info = game.reset(seed=int(seed % 2**31))
        search = Search(st["simulator"], st["model"], st["search"], rng)
        for _ in range(int(rng.integers(0, max_ply + 1))):
            result = search.run(info, moves=game.legal_moves(), belief=game.belief)
            info, terminal, truncated = game.step(result.moves[_pick(result)].move)
            if terminal or truncated:
                return None
        legal = game.legal_moves()
        obs = info.observation
        bag = int(obs["bag_size"])
        if len(legal) < 2 or bag < 7:
            return None
        ours = search.run(info, moves=legal, belief=game.belief)
        mine = ours.moves[_pick(ours)]
        ti = st["sim"].choose(obs, legal)
        root = int(obs["player"])
        row = {"seed": int(seed), "bag": bag, "lead": int(obs["scores"][root] - obs["scores"][1 - root]),
               "open_triples_before": open_triples(obs["board"]),
               "differ": mine.move != legal[ti].move}
        leave_values = {k: e for k, e, _ in st["wide"].ranked(obs)}
        row["ours"] = describe(obs, mine.move, mine.score, leave_values)
        row["theirs"] = describe(obs, legal[ti].move, legal[ti].score, leave_values)
        if not row["differ"]:
            return row
        stats = {"theirs": [], "ours": []}
        for k in range(samples):
            world = st["simulator"].determinize(info, game.belief.sample())
            s = int(rng.integers(0, 2**63 - 1))
            stats["theirs"].append(_rollout(world, root, legal[ti].move, s))
            stats["ours"].append(_rollout(world, root, mine.move, s))
        for side, rs in stats.items():
            spread = np.array([r[0] for r in rs])
            row[side].update(
                spread=float(spread.mean()), win=float(((np.sign(spread) + 1) / 2).mean()),
                reply=float(np.mean([r[1] for r in rs if r[1] is not None] or [np.nan])),
                next=float(np.mean([r[2] for r in rs if r[2] is not None] or [np.nan])),
                next_bingo=float(np.mean([r[3] for r in rs])))
        row["points"] = row["theirs"]["spread"] - row["ours"]["spread"]
        row["wins"] = row["theirs"]["win"] - row["ours"]["win"]
        return row
    finally:
        game.close()


def _mean_se(xs):
    xs = np.asarray([x for x in xs if x is not None and not math.isnan(x)], dtype=np.float64)
    if len(xs) < 2:
        return float("nan"), float("nan"), len(xs)
    return float(xs.mean()), float(xs.std(ddof=1) / math.sqrt(len(xs))), len(xs)


def report(rows):
    rows = [r for r in rows if r is not None]
    differ = [r for r in rows if r["differ"]]
    out = [f"{len(rows)} positions (bag >= 7), picks differ on {len(differ)} "
           f"({100 * len(differ) / max(1, len(rows)):.0f}%)"]
    p = _mean_se([r["points"] for r in differ])
    w = _mean_se([r["wins"] for r in differ])
    out.append(f"Quackle pick better by {p[0]:+.2f} ± {p[1]:.2f} pts, {100 * w[0]:+.1f} ± {100 * w[1]:.1f}% wins "
               f"(on differing positions)")
    out.append("\nAverage of each feature on differing positions (theirs - ours, ± s.e.):")
    for name in ("score", "leave_value", "tiles", "leave_vowels", "leave_dups", "open_triples_after",
                 "reply", "next", "next_bingo"):
        d = _mean_se([(r["theirs"].get(name) - r["ours"].get(name))
                      if r["theirs"].get(name) is not None and r["ours"].get(name) is not None else None
                      for r in differ])
        o = _mean_se([r["ours"].get(name) for r in differ])
        out.append(f"  {name:<20} ours {o[0]:7.2f}   theirs - ours {d[0]:+7.2f} ± {d[1]:.2f}")
    for name in ("keeps_blank", "keeps_s", "plays_blank", "plays_s"):
        a = np.mean([r["ours"][name] for r in differ]) if differ else float("nan")
        b = np.mean([r["theirs"][name] for r in differ]) if differ else float("nan")
        out.append(f"  {name:<20} ours {100 * a:5.1f}%   theirs {100 * b:5.1f}%")
    ex_o = sum(r["ours"]["kind"] == "exchange" for r in rows)
    ex_t = sum(r["theirs"]["kind"] == "exchange" for r in rows)
    out.append(f"  exchanges            ours {ex_o}   theirs {ex_t}  (of {len(rows)} positions)")

    def bucket(title, groups):
        out.append(f"\n{title}")
        for label, rs in groups:
            p = _mean_se([r["points"] for r in rs])
            w = _mean_se([r["wins"] for r in rs])
            out.append(f"  {label:<46} n={p[2]:4d}  {p[0]:+6.2f} ± {p[1]:4.2f} pts  "
                       f"{100 * w[0]:+5.1f} ± {100 * w[1]:4.1f}% wins")

    lv = [r for r in differ if r["ours"]["leave_value"] is not None and r["theirs"]["leave_value"] is not None]
    bucket("Disagreement type (positive = Quackle's pick better):", [
        ("we exchange, they play", [r for r in differ if r["ours"]["kind"] == "exchange" and r["theirs"]["kind"] != "exchange"]),
        ("they exchange, we play", [r for r in differ if r["theirs"]["kind"] == "exchange" and r["ours"]["kind"] != "exchange"]),
        ("both place: we score more, keep worse leave", [r for r in lv if r["ours"]["kind"] == r["theirs"]["kind"] == "place"
                                                         and r["ours"]["score"] > r["theirs"]["score"]
                                                         and r["ours"]["leave_value"] < r["theirs"]["leave_value"]]),
        ("both place: we score less, keep better leave", [r for r in lv if r["ours"]["kind"] == r["theirs"]["kind"] == "place"
                                                          and r["ours"]["score"] < r["theirs"]["score"]
                                                          and r["ours"]["leave_value"] > r["theirs"]["leave_value"]]),
        ("both place: we score less AND worse leave", [r for r in lv if r["ours"]["kind"] == r["theirs"]["kind"] == "place"
                                                       and r["ours"]["score"] <= r["theirs"]["score"]
                                                       and r["ours"]["leave_value"] <= r["theirs"]["leave_value"]]),
        ("both place: we score more AND better leave", [r for r in lv if r["ours"]["kind"] == r["theirs"]["kind"] == "place"
                                                        and r["ours"]["score"] >= r["theirs"]["score"]
                                                        and r["ours"]["leave_value"] >= r["theirs"]["leave_value"]]),
    ])
    bucket("Board openness (triple-word squares left open):", [
        ("we leave more triples open", [r for r in differ if r["ours"]["open_triples_after"] > r["theirs"]["open_triples_after"]]),
        ("same", [r for r in differ if r["ours"]["open_triples_after"] == r["theirs"]["open_triples_after"]]),
        ("we leave fewer open", [r for r in differ if r["ours"]["open_triples_after"] < r["theirs"]["open_triples_after"]]),
    ])
    bucket("By score situation:", [
        ("we lead by > 30", [r for r in differ if r["lead"] > 30]),
        ("within 30", [r for r in differ if abs(r["lead"]) <= 30]),
        ("we trail by > 30", [r for r in differ if r["lead"] < -30]),
    ])
    bucket("Power tiles:", [
        ("we play the blank, they keep it", [r for r in differ if r["ours"]["plays_blank"] and r["theirs"]["keeps_blank"]]),
        ("we keep the blank, they play it", [r for r in differ if r["ours"]["keeps_blank"] and r["theirs"]["plays_blank"]]),
        ("we play an S, they keep it", [r for r in differ if r["ours"]["plays_s"] and not r["theirs"]["plays_s"] and r["theirs"]["keeps_s"]]),
        ("we keep an S, they play it", [r for r in differ if r["ours"]["keeps_s"] and r["theirs"]["plays_s"] and not r["ours"]["plays_s"]]),
    ])
    bucket("By bag:", [
        ("opening (bag >= 60)", [r for r in differ if r["bag"] >= 60]),
        ("middle (bag 20-59)", [r for r in differ if 20 <= r["bag"] < 60]),
        ("late (bag 7-19)", [r for r in differ if r["bag"] < 20]),
    ])
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint")
    parser.add_argument("--report", help="only print the report for an existing JSONL")
    parser.add_argument("--prior-weight", type=float, default=1.0)
    parser.add_argument("--raw", action="store_true", help="agent plays its policy prior's argmax")
    parser.add_argument("--quackle-seconds", type=int, default=20)
    parser.add_argument("--positions", type=int, default=1000)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--max-ply", type=int, default=24)
    parser.add_argument("--seed", type=int, default=70000)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.report:
        print(report([json.loads(line) for line in open(args.report, encoding="utf-8")]))
        return
    tasks = [(args.seed + 7919 * i, args.max_ply, args.samples)
             for i in range(int(args.positions * 1.6) + 16)]
    rows, started = [], time.time()
    pool = get_context("spawn").Pool(args.workers, _init,
                                     (args.checkpoint, args.quackle_seconds, args.prior_weight, args.raw))
    with open(args.output, "a", encoding="utf-8") as handle:
        for row in pool.imap_unordered(_position, tasks):
            if row is None:
                continue
            rows.append(row)
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            if len(rows) % 100 == 0:
                print(f"{len(rows)} positions ({time.time() - started:.0f}s)", flush=True)
            if len(rows) >= args.positions:
                break
    print(f"\nFINAL ({time.time() - started:.0f}s)\n" + report(rows), flush=True)
    for worker in pool._pool:
        worker.kill()
    os._exit(0)


if __name__ == "__main__":
    main()

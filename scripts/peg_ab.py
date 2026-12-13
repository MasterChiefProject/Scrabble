"""Paired pre-endgame test: several search settings continue the SAME positions.

Each task (seed) plays one game with the base agent against Quackle's static player
until it is the agent's turn with 1 <= bag <= --max-bag (the pre-endgame). Every arm
then restarts that exact position (same game seed and moves, so the same bag order)
and plays it to the end against Quackle's championship player (--quackle-seconds).
Arms only differ from their first different decision on, so the paired differences
measure the pre-endgame play alone, with far less noise than whole games.
Quackle's simulation is not seeded, so identical play can still end differently.

  python scripts/peg_ab.py run --checkpoint CK --positions 400 --output rows.jsonl \\
      --arm base: --arm peg1:peg_one=true --arm pegsim:peg_one=true,pegsim_bag=7
  python scripts/peg_ab.py analyse rows.jsonl [--baseline base]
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

_STATE = {}


def _parse_value(text):
    if text in ("true", "false"):
        return text == "true"
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def _arms(specs):
    arms = {}
    for spec in specs:
        name, _, rest = spec.partition(":")
        arms[name] = {k: _parse_value(v) for k, v in
                      (item.split("=", 1) for item in rest.split(",") if item)}
    return arms


def _init(checkpoint, arms, base_overrides, seconds, device):
    import torch
    torch.set_num_threads(1)
    from rackzero.checkpoints import checkpoint_config, load_checkpoint, model_from_checkpoint
    from rackzero.evaluation import evaluation_search_config
    from rackzero.game import Simulator
    from rackzero.models.networks import NetworkEvaluator
    from rackzero.quackle import QuackleEngine
    from rackzero.search import SearchConfig
    from rackzero.training import lexicon_for
    ck = load_checkpoint(checkpoint)
    cfg = checkpoint_config(ck)
    words = lexicon_for(cfg).words
    base = evaluation_search_config(replace(SearchConfig(**asdict(cfg.search)), **base_overrides))
    model = model_from_checkpoint(ck, "best_model").to(device)
    _STATE.update(model=NetworkEvaluator(model, device=device).eval(), words=words, base=base,
                  arms={name: replace(base, **o) for name, o in arms.items()},
                  simulator=Simulator(words, movegen=base.movegen),
                  static=QuackleEngine(words), sim=QuackleEngine(words, sim_seconds=seconds))


def _game(seed):
    from rackzero.belief import leave_likelihood
    from rackzero.game import Game
    base = _STATE["base"]
    return Game(_STATE["words"], max_turns=200, particles=base.particles,
                rng=np.random.default_rng(np.random.SeedSequence([seed, 2])),
                movegen=base.movegen, belief_likelihood=leave_likelihood(base.belief_beta))


def _key(move):
    return [move.kind, move.row, move.col, move.direction, move.word, list(move.blanks),
            move.exchange]


def _snapshot(obs):
    return (obs["board"].tobytes(), np.asarray(obs["rack"]).tobytes(),
            tuple(np.asarray(obs["scores"]).tolist()), int(obs["bag_size"]), int(obs["player"]))


def _task(task):
    from rackzero.search import Search
    seed, max_bag, min_bag = task
    st = _STATE
    seat = seed % 2
    game = _game(seed)
    played = []
    try:
        info = game.reset(seed=seed)
        search = Search(st["simulator"], st["model"], st["base"],
                        np.random.default_rng(np.random.SeedSequence([seed, 5])))
        for _ in range(200):
            obs = info.observation
            player, bag = int(obs["player"]), int(obs["bag_size"])
            if player == seat and min_bag <= bag <= max_bag:
                break
            if player == seat and bag < min_bag:
                return None
            moves = game.legal_moves()
            if player == seat:
                result = search.run(info, moves=moves, belief=game.belief)
                move = result.moves[int(result.selected)].move
            else:
                move = moves[st["static"].choose(obs, moves)].move
            played.append(move)
            info, terminal, truncated = game.step(move)
            if terminal or truncated:
                return None
        else:
            return None
        start = _snapshot(info.observation)
        bag0 = int(info.observation["bag_size"])
        spread0 = float(info.observation["scores"][seat] - info.observation["scores"][1 - seat])
    finally:
        game.close()
    row = {"seed": seed, "seat": seat, "bag": bag0, "spread": spread0, "ply": len(played),
           "arms": {}}
    for name, config in st["arms"].items():
        game = _game(seed)
        try:
            info = game.reset(seed=seed)
            for move in played:
                info, _, _ = game.step(move)
            if _snapshot(info.observation) != start:
                raise RuntimeError(f"replay of seed {seed} did not reproduce the position")
            search = Search(st["simulator"], st["model"], config,
                            np.random.default_rng(np.random.SeedSequence([seed, 7])))
            ours, ours_t, t0 = [], 0.0, time.perf_counter()
            terminal = truncated = False
            for _ in range(200):
                obs = info.observation
                moves = game.legal_moves()
                if int(obs["player"]) == seat:
                    t = time.perf_counter()
                    result = search.run(info, moves=moves, belief=game.belief)
                    ours_t += time.perf_counter() - t
                    move = result.moves[int(result.selected)].move
                    ours.append([int(obs["bag_size"]), _key(move)])
                else:
                    move = moves[st["sim"].choose(obs, moves)].move
                info, terminal, truncated = game.step(move)
                if terminal or truncated:
                    break
            if not terminal or truncated:
                row["arms"][name] = None
                continue
            sc = np.asarray(game.scores)
            margin = float(sc[seat] - sc[1 - seat])
            row["arms"][name] = {"margin": margin, "win": 1.0 if margin > 0 else 0.5 if margin == 0 else 0.0,
                                 "ours": ours, "our_seconds": ours_t,
                                 "seconds": time.perf_counter() - t0}
        finally:
            game.close()
    return row


def run(args):
    arms = _arms(args.arm)
    base = {k: _parse_value(v) for k, v in (s.split("=", 1) for s in args.base_set)}
    tasks = [(args.seed + i, args.max_bag, args.min_bag) for i in range(int(args.positions * 1.6) + 8)]
    done = set()
    if os.path.exists(args.output):
        done = {json.loads(line)["seed"] for line in open(args.output, encoding="utf-8")}
        tasks = [t for t in tasks if t[0] not in done]
    pool = get_context("spawn").Pool(args.workers, _init,
                                      (args.checkpoint, arms, base, args.quackle_seconds, args.device))
    n, started = len(done), time.time()
    with open(args.output, "a", encoding="utf-8") as handle:
        for row in pool.imap_unordered(_task, tasks):
            if row is None or any(v is None for v in row["arms"].values()):
                continue
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            n += 1
            if n % 20 == 0:
                print(f"{n} positions ({time.time() - started:.0f}s)", flush=True)
            if n >= args.positions:
                break
    print(f"collected {n} positions -> {args.output}", flush=True)
    for worker in pool._pool:
        worker.kill()
    os._exit(0)


def analyse(args):
    rows = [json.loads(line) for line in open(args.rows, encoding="utf-8")]
    names = list(rows[0]["arms"])
    print(f"{len(rows)} positions; bag at start: "
          + ", ".join(f"{b}:{sum(r['bag'] == b for r in rows)}" for b in sorted({r['bag'] for r in rows})))
    print(f"\n{'arm':<12}{'win':>8}{'margin':>9}{'our s/pos':>11}{'s/pos':>8}")
    for a in names:
        w = np.mean([r["arms"][a]["win"] for r in rows])
        m = np.mean([r["arms"][a]["margin"] for r in rows])
        t = np.mean([r["arms"][a]["our_seconds"] for r in rows])
        s = np.mean([r["arms"][a]["seconds"] for r in rows])
        print(f"{a:<12}{w:>8.3f}{m:>+9.1f}{t:>11.1f}{s:>8.1f}")
    base = args.baseline or names[0]
    print(f"\nPaired differences vs {base} (mean ± 1 SE; 95% = ±1.96 SE):")
    for a in names:
        if a == base:
            continue
        dw = np.array([r["arms"][a]["win"] - r["arms"][base]["win"] for r in rows])
        dm = np.array([r["arms"][a]["margin"] - r["arms"][base]["margin"] for r in rows])
        same = np.mean([r["arms"][a]["ours"][0][1] == r["arms"][base]["ours"][0][1] for r in rows])
        se = lambda x: x.std(ddof=1) / math.sqrt(len(x))
        print(f"  {a:<10} win {100 * dw.mean():+6.1f} ± {100 * se(dw):4.1f} pts   "
              f"margin {dm.mean():+6.1f} ± {se(dm):4.1f}   same first move {same:.2f}")
        for lo, hi in ((1, 1), (2, 4), (5, 7)):
            sub = [i for i, r in enumerate(rows) if lo <= r["bag"] <= hi]
            if len(sub) > 2:
                print(f"      start bag {lo}-{hi}: n={len(sub):4d}  win {100 * dw[sub].mean():+6.1f} "
                      f"± {100 * se(dw[sub]):4.1f}  margin {dm[sub].mean():+6.1f} ± {se(dm[sub]):4.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--arm", action="append", required=True, help="name:key=value,key=value")
    r.add_argument("--base-set", action="append", default=[], help="search override for all arms")
    r.add_argument("--positions", type=int, default=400)
    r.add_argument("--max-bag", type=int, default=7)
    r.add_argument("--min-bag", type=int, default=1)
    r.add_argument("--quackle-seconds", type=int, default=20)
    r.add_argument("--seed", type=int, default=100000)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--device", default="cpu")
    r.add_argument("--output", required=True)
    a = sub.add_parser("analyse")
    a.add_argument("rows")
    a.add_argument("--baseline")
    args = parser.parse_args()
    run(args) if args.cmd == "run" else analyse(args)


if __name__ == "__main__":
    main()

"""Mid-game pick quality: does a search pick better moves than the plain network?

Positions come from self-play games of the network (Q agent), at a random ply, kept
when msim's range applies (--min-bag <= bag <= --max-bag). At each position every arm
picks a move: search arms (``name:key=value,...`` SearchConfig overrides on top of the
evaluation config), and optional engine arms ``quackle`` (championship player,
--quackle-seconds) and ``magpie`` (--magpie-seconds). Every distinct pick is valued by
--samples full-game rollouts on common sampled worlds (opponent rack from the mover's
belief, same bag order for every pick), both sides played by Quackle's STATIC player: a
neutral yardstick that is none of the arms. Caveat: a static-player yardstick may
favour moves that suit static play.

Reports per arm, paired against --baseline: mean gain in final spread (points) and in
rollout win rate, with standard errors, how often its pick differs, and seconds per move.

  python scripts/pick_quality.py --checkpoint CK --arm net: --arm msim:msim_lo=8 \\
      --engine quackle --engine magpie --positions 600 --samples 48 --workers 8 --output rows.jsonl
  python scripts/pick_quality.py analyse rows.jsonl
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


def _init(checkpoint, arms, base_overrides, engines, quackle_seconds, magpie_seconds):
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
    eng = {}
    if "quackle" in engines:
        eng["quackle"] = QuackleEngine(words, sim_seconds=quackle_seconds)
    for spec in engines:
        # "magpie" or "magpie@LEAVES" (MAGPIE with leave table LEAVES from MAGPIE_LEAVES_ROOT)
        if spec.split("@")[0] == "magpie":
            from rackzero.magpie import MagpieEngine
            leaves = spec.split("@")[1] if "@" in spec else None
            eng[spec] = MagpieEngine(seconds=magpie_seconds, seed=os.getpid(), leaves=leaves,
                                     root=os.environ.get("MAGPIE_LEAVES_ROOT") if leaves else None)
    for spec in engines:
        # "csim[@scale[@iterations[@candidates[@plies]]]]": Corvid's own simulation with the
        # leave table RACKZERO_CSIM_LEAVES (default runs/leaves/CORVID50.csv); "cstatic[@scale]":
        # its static player (best score + Corvid leave, no simulation).
        name, *args = spec.split("@")
        if name in ("csim", "cstatic"):
            from rackzero.csim import CorvidSim
            scale = float(args[0]) if args else 1.5
            sim = CorvidSim(words, os.environ.get("RACKZERO_CSIM_LEAVES", "runs/leaves/CORVID50.csv"),
                            scale, iterations=int(args[1]) if len(args) > 1 else 200,
                            candidates=int(args[2]) if len(args) > 2 else 12,
                            plies=int(args[3]) if len(args) > 3 else 2, seed=os.getpid())
            if name == "cstatic":
                sim.iterations, sim.plies = 1, 0
                sim.choose = _static_choose(sim)
            eng[spec] = sim
    model = NetworkEvaluator(model_from_checkpoint(ck, "best_model")).eval()
    # An arm may name its own network: "ft:checkpoint=path" (same search config).
    models, configs = {}, {}
    for name, o in arms.items():
        o = dict(o)
        path = o.pop("checkpoint", None)
        models[name] = (model if path is None else
                        NetworkEvaluator(model_from_checkpoint(load_checkpoint(path), "best_model")).eval())
        configs[name] = replace(base, **o)
    _STATE.update(model=model, models=models,
                  words=words, base=base, engines=eng,
                  arms=configs,
                  simulator=Simulator(words, movegen=base.movegen), static=QuackleEngine(words))


def _static_choose(sim):
    """Corvid's static player: the best candidate by score + leave (no simulation)."""
    def choose(observation, moves):
        from rackzero.features import unseen_counts
        from rackzero.game import InformationState
        from rackzero.quackle import move_key
        rows = sim.simulate(observation, unseen_counts(InformationState(observation, ())),
                            iterations=1, plies=0)
        board = np.asarray(observation["board"]).reshape(15, 15)
        index = {move_key(board, m.move): i for i, m in enumerate(moves)}
        for row in sorted(rows, key=lambda r: -r["static"]):
            if move_key(board, row["move"]) in index:
                return index[move_key(board, row["move"])]
        raise RuntimeError("cstatic: no legal candidate")
    return choose


def _rollout(world, root, move, seed, max_plies=80):
    sim, static = _STATE["simulator"], _STATE["static"]
    rng = np.random.default_rng(seed)
    world = sim.step(world, move, rng)
    for _ in range(max_plies):
        if world.terminal:
            break
        obs = world.information().observation
        moves = sim.legal_moves(world, rng)
        world = sim.step(world, moves[static.choose(obs, moves)].move, rng)
    scores = world.observation["scores"]
    return float(scores[root] - scores[1 - root])


def _key(move):
    return (move.kind, move.row, move.col, move.direction, move.word, tuple(move.blanks),
            str(move.exchange))


def _describe(obs, scored):
    """Readable move, its score, and the mover's leave after it."""
    from rackzero.game import used_tiles
    from scrabble_gym.environment import ALPHABET
    move = scored.move
    if move.kind == "pass":
        text = "pass"
    elif move.kind == "exchange":
        text = f"exch {move.exchange}"
    else:
        coord = (f"{move.row + 1}{chr(65 + move.col)}" if move.direction == 0
                 else f"{chr(65 + move.col)}{move.row + 1}")
        text = f"{coord} " + "".join(c.lower() if i in move.blanks else c
                                     for i, c in enumerate(move.word))
    leave = np.asarray(obs["rack"], dtype=np.int64) - used_tiles(obs, move)
    return {"move": text, "score": int(scored.score), "kind": move.kind,
            "tiles": int(sum(np.asarray(obs["rack"]) - leave)),
            "leave": "".join(c * int(n) for c, n in zip(ALPHABET, leave))}


def _position(task):
    from rackzero.game import Game
    from rackzero.search import Search
    seed, max_ply, samples, min_bag, max_bag = task
    st = _STATE
    rng = np.random.default_rng(seed)
    game = Game(st["words"], particles=st["base"].particles, rng=np.random.default_rng(seed + 1),
                movegen=st["base"].movegen)
    try:
        info = game.reset(seed=int(seed % 2**31))
        driver = Search(st["simulator"], st["model"], st["base"], np.random.default_rng(seed + 2))
        for _ in range(int(rng.integers(0, max_ply + 1))):
            r = driver.run(info, moves=game.legal_moves(), belief=game.belief)
            info, terminal, truncated = game.step(r.moves[int(r.selected)].move)
            if terminal or truncated:
                return None
        obs = info.observation
        bag = int(obs["bag_size"])
        legal = game.legal_moves()
        if not (min_bag <= bag <= max_bag) or len(legal) < 2:
            return None
        picks, secs = {}, {}
        for name, config in st["arms"].items():
            t = time.perf_counter()
            r = Search(st["simulator"], st["models"][name], config,
                       np.random.default_rng([seed, 9])).run(info, moves=legal, belief=game.belief)
            secs[name] = time.perf_counter() - t
            picks[name] = r.moves[int(r.selected)]
        for name, engine in st["engines"].items():
            t = time.perf_counter()
            picks[name] = legal[engine.choose(obs, legal)]
            secs[name] = time.perf_counter() - t
        described = {n: _describe(obs, m) for n, m in picks.items()}
        picks = {n: m.move for n, m in picks.items()}
        distinct = {}
        for name, move in picks.items():
            distinct.setdefault(_key(move), move)
        root = int(obs["player"])
        values = {k: np.zeros(samples) for k in distinct}
        for s in range(samples):
            world = st["simulator"].determinize(info, game.belief.sample())
            roll_seed = int(rng.integers(0, 2**63 - 1))
            for k, move in distinct.items():
                values[k][s] = _rollout(world, root, move, roll_seed)
        from scrabble_gym.environment import ALPHABET
        scores = obs["scores"]
        return {"seed": int(seed), "bag": bag, "seconds": secs, "picks": described,
                "rack": "".join(c * int(n) for c, n in zip(ALPHABET, obs["rack"])),
                "spread": int(scores[root] - scores[1 - root]),
                "point_sd": {n: float(values[_key(m)].std()) for n, m in picks.items()},
                "points": {n: float(values[_key(m)].mean()) for n, m in picks.items()},
                "wins": {n: float(((values[_key(m)] > 0) + 0.5 * (values[_key(m)] == 0)).mean())
                         for n, m in picks.items()},
                "same": {n: _key(m) == _key(picks[next(iter(picks))]) for n, m in picks.items()}}
    finally:
        game.close()


def analyse(rows, baseline=None):
    names = list(rows[0]["points"])
    baseline = baseline or names[0]
    print(f"{len(rows)} positions; bag {min(r['bag'] for r in rows)}-{max(r['bag'] for r in rows)}; "
          f"yardstick: Quackle static rollouts; paired vs {baseline}")
    print(f"{'arm':<14}{'points gain':>18}{'win gain (pts)':>20}{'differs':>9}{'s/move':>8}")
    for name in names:
        dp = np.array([r["points"][name] - r["points"][baseline] for r in rows])
        dw = 100 * np.array([r["wins"][name] - r["wins"][baseline] for r in rows])
        se = lambda x: x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
        differ = np.mean([r["points"][name] != r["points"][baseline] for r in rows])
        secs = np.mean([r["seconds"][name] for r in rows])
        print(f"{name:<14}{dp.mean():+8.2f} ± {se(dp):5.2f}{dw.mean():+10.2f} ± {se(dw):5.2f}"
              f"{differ:9.2f}{secs:8.1f}")
        for lo, hi in ((8, 19), (20, 59), (60, 100)):
            sub = [i for i, r in enumerate(rows) if lo <= r["bag"] <= hi]
            if len(sub) > 1 and name != baseline:
                print(f"    bag {lo:>2}-{hi:<3} n={len(sub):4d}  {dp[sub].mean():+6.2f} ± {se(dp[sub]):4.2f} pts"
                      f"  {dw[sub].mean():+6.2f} ± {se(dw[sub]):4.2f} win")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "analyse":
        p = argparse.ArgumentParser()
        p.add_argument("cmd"); p.add_argument("rows"); p.add_argument("--baseline")
        a = p.parse_args()
        analyse([json.loads(l) for l in open(a.rows)], a.baseline)
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--arm", action="append", required=True, help="name:key=value,...")
    p.add_argument("--base-set", action="append", default=[])
    p.add_argument("--engine", action="append", default=[], help="quackle, magpie, magpie@LEAVES, csim[@scale@iters@cands@plies], cstatic[@scale]")
    p.add_argument("--quackle-seconds", type=int, default=20)
    p.add_argument("--magpie-seconds", type=float, default=10.0)
    p.add_argument("--positions", type=int, default=600)
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--min-bag", type=int, default=8)
    p.add_argument("--max-bag", type=int, default=100)
    p.add_argument("--max-ply", type=int, default=36)
    p.add_argument("--seed", type=int, default=500000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    base = {k: _parse_value(v) for k, v in (s.split("=", 1) for s in a.base_set)}
    tasks = [(a.seed + 7919 * i, a.max_ply, a.samples, a.min_bag, a.max_bag)
             for i in range(int(a.positions * 2) + 8)]
    pool = get_context("spawn").Pool(a.workers, _init, (a.checkpoint, _arms(a.arm), base, a.engine,
                                                       a.quackle_seconds, a.magpie_seconds))
    rows, started = [], time.time()
    with open(a.output, "a", encoding="utf-8") as handle:
        for row in pool.imap_unordered(_position, tasks):
            if row is None:
                continue
            rows.append(row)
            handle.write(json.dumps(row) + "\n"); handle.flush()
            if len(rows) % 25 == 0:
                print(f"{len(rows)} positions ({time.time() - started:.0f}s)", flush=True)
            if len(rows) >= a.positions:
                break
    analyse(rows)
    sys.stdout.flush()
    for worker in pool._pool:
        worker.kill()
    os._exit(0)


if __name__ == "__main__":
    main()

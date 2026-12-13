"""Corvid's learned leave values as a MAGPIE leave table (KLV2), probed from the Q head.

For a position with >= 7 tiles in the bag, exchanging changes nothing on the board, so
100 * (Q(exchange keeping L) - Q(exchange all 7)) is the network's value, in points of
final spread, of keeping leave L (and drawing the rest). Every leave L that MAGPIE's
table lists (only the key list is read from --keys; none of its values) is probed in
--contexts self-play positions of the network: the rack is L plus random unseen tiles,
and each record also scores up to 30 other subsets of that rack. A leave's value is the
mean over every probe of it. Writes ``leave,value`` CSV that MAGPIE's
``convert csv2klv`` turns into a .klv2, so MAGPIE's simulation can run on Corvid's
leaves instead of its own.

  python scripts/corvid_leaves.py --keys results/NWLWOW24_leaves.csv --contexts 4 \\
      --workers 16 --output runs/leaves/CORVID50.csv
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from itertools import combinations
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
_STATE = {}
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ?"


def _counts(leave: str) -> np.ndarray:
    c = np.zeros(27, dtype=np.int64)
    for ch in leave:
        c[LETTERS.index(ch)] += 1
    return c


def _key(counts) -> str:
    return "?" * int(counts[26]) + "".join(LETTERS[i] * int(counts[i]) for i in range(26))


def _init(checkpoint, keys):
    import torch
    torch.set_num_threads(1)
    from rackzero.checkpoints import checkpoint_config, load_checkpoint, model_from_checkpoint
    from rackzero.evaluation import evaluation_search_config
    from rackzero.game import Simulator
    from rackzero.models.networks import NetworkEvaluator
    from rackzero.search import SearchConfig
    from rackzero.training import lexicon_for
    ck = load_checkpoint(checkpoint)
    cfg = checkpoint_config(ck)
    words = lexicon_for(cfg).words
    base = evaluation_search_config(replace(SearchConfig(**asdict(cfg.search)),
                                            q_objective="spread", movegen="quackle", csim_lo=0))   # contexts: network only
    net = model_from_checkpoint(ck, "best_model").eval()
    _STATE.update(net=net, evaluator=NetworkEvaluator(net).eval(), words=words, base=base,
                  simulator=Simulator(words, movegen=base.movegen), keys=keys)


def _context(seed, min_bag):
    """A position of the network's own self-play with >= min_bag tiles in the bag."""
    from rackzero.game import Game, DISTRIBUTION, board_counts
    from rackzero.search import Search
    st = _STATE
    for attempt in range(20):
        rng = np.random.default_rng([seed, attempt])
        game = Game(st["words"], particles=st["base"].particles,
                    rng=np.random.default_rng([seed, attempt, 1]), movegen=st["base"].movegen)
        try:
            info = game.reset(seed=int((seed * 31 + attempt) % 2**31))
            driver = Search(st["simulator"], st["evaluator"], st["base"],
                            np.random.default_rng([seed, attempt, 2]))
            ok = True
            for _ in range(int(rng.integers(0, 16))):
                r = driver.run(info, moves=game.legal_moves(), belief=game.belief)
                info, terminal, truncated = game.step(r.moves[int(r.selected)].move)
                if terminal or truncated:
                    ok = False
                    break
            if ok and int(info.observation["bag_size"]) >= min_bag:
                pool = (DISTRIBUTION - board_counts(info.observation)).astype(np.int64)
                return info, pool   # pool: tiles not on the board (own rack + unseen)
        finally:
            game.close()
    raise RuntimeError("no context found")


def _probe(task):
    import torch
    from rackzero.features import belief_from_mean, encode_record, stack_records, to_tensors
    from rackzero.game import InformationState
    from scrabble_gym.environment import Move, ScoredMove
    seed, indices, min_bag = task
    st = _STATE
    info, pool = _context(seed, min_bag)
    rng = np.random.default_rng([seed, 99])
    keys = st["keys"]
    records, leaves = [], []
    for idx in indices:
        target = _counts(keys[idx])
        rest = pool - target
        if np.any(rest < 0):
            continue
        bag = np.repeat(np.arange(27), rest)
        fill = rng.choice(bag, size=7 - int(target.sum()), replace=False)
        rack = target + np.bincount(fill, minlength=27)
        obs = dict(info.observation)
        obs["rack"] = rack.astype(obs["rack"].dtype if hasattr(obs["rack"], "dtype") else np.int64)
        probe_info = InformationState(obs, info.history)
        tiles = np.repeat(np.arange(27), rack)
        subsets = {}
        for size in range(0, 7):
            for combo in combinations(range(7), size):
                kept = np.bincount(tiles[list(combo)], minlength=27)
                subsets.setdefault(_key(kept), kept)
        names = [k for k in subsets if k not in ("", keys[idx])]
        rng.shuffle(names)
        names = ["", keys[idx]] + names[:30]
        moves = tuple(ScoredMove(Move("exchange", exchange=_key(rack - subsets.get(n, _counts(n)))), 0)
                      for n in names)
        records.append(encode_record(probe_info, moves, belief_from_mean(probe_info, None), 32))
        leaves.append(names)
    sums, counts = {}, {}
    net = st["net"]
    with torch.no_grad():
        for s in range(0, len(records), 256):
            batch = to_tensors(stack_records(records[s:s + 256]), "cpu")
            q = net(batch)["q"].numpy()
            for row, names in zip(q, leaves[s:s + 256]):
                for j, name in enumerate(names[1:], start=1):
                    v = 100.0 * float(row[j] - row[0])
                    sums[name] = sums.get(name, 0.0) + v
                    counts[name] = counts.get(name, 0) + 1
    return sums, counts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="results/checkpoints/corvid-it50.pt")
    p.add_argument("--keys", required=True, help="CSV whose first column lists the leaves")
    p.add_argument("--contexts", type=int, default=4, help="targeted probes per leave")
    p.add_argument("--chunk", type=int, default=400, help="leaves probed per context")
    p.add_argument("--min-bag", type=int, default=14)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="only the first N leaves (testing)")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    keys = [line.split(",", 1)[0].strip() for line in open(a.keys) if line.strip()]
    if a.limit:
        keys = keys[:a.limit]
    rng = np.random.default_rng(a.seed)
    tasks = []
    for rep in range(a.contexts):
        order = rng.permutation(len(keys))
        for s in range(0, len(order), a.chunk):
            tasks.append((a.seed + len(tasks) * 7919 + 1, order[s:s + a.chunk].tolist(), a.min_bag))
    pool = get_context("spawn").Pool(a.workers, _init, (a.checkpoint, keys))
    sums, counts, started = {}, {}, time.time()
    for n, (s, c) in enumerate(pool.imap_unordered(_probe, tasks), 1):
        for k, v in s.items():
            sums[k] = sums.get(k, 0.0) + v
            counts[k] = counts.get(k, 0) + c[k]
        if n % max(1, len(tasks) // 20) == 0:
            print(f"{n}/{len(tasks)} contexts ({time.time() - started:.0f}s)", flush=True)
    # Leaves never probed (tiles not available in any context: rare) get the sum of their
    # single-tile values plus the mean residual of probed leaves of the same size.
    single = {k: sums[k] / counts[k] for k in sums if len(k) == 1}
    missing = [k for k in keys if k not in counts]
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as h:
        for k in keys:
            v = sums[k] / counts[k] if k in counts else sum(single.get(ch, 0.0) for ch in k)
            h.write(f"{k},{v:.6f}\n")
    n = np.array([counts.get(k, 0) for k in keys])
    print(f"wrote {out}: {len(keys)} leaves, probes per leave median {np.median(n):.0f}, "
          f"min {n.min()}, never probed {len(missing)}", flush=True)
    sys.stdout.flush()
    for w in pool._pool:
        w.kill()
    os._exit(0)


if __name__ == "__main__":
    main()

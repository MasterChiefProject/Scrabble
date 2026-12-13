"""Fixed probe dataset for the knowledge-extraction study (Corvid vs the AlphaZero chess studies).

Positions come from games of Quackle's STATIC player against itself, so every checkpoint
is probed on the same positions, none of them from Corvid's own play. Each position is
stored as the network's input record (the mover's view: board, rack, unseen tiles,
belief summary from the game's particle filter, public scalars, and a 32-move shortlist
that always contains Quackle's pick) together with labels that need the hidden state
or the game's future:

  game, ply, player        game id and ply; positions of one game stay in one split
  chosen                   index of Quackle's pick in the shortlist
  cand_equity              Quackle static equity of each shortlist move (NaN if unranked)
  legal_n, max_score       number of legal moves and the best score available
  bingos                   number of legal moves that play all 7 tiles
  opp_rack                 the opponent's actual rack (27 counts; never a network input)
  final_spread, win        the game's final spread and result from the mover's view

Board, rack and bag concepts are computed later from the stored records.

  python scripts/probe_dataset.py --games 4400 --workers 8 --output runs/probe/data
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
_STATE = {}
K = 32


def _init(checkpoint):
    import torch
    torch.set_num_threads(1)
    from rackzero.checkpoints import checkpoint_config, load_checkpoint
    from rackzero.quackle import QuackleEngine
    from rackzero.search import SearchConfig
    from rackzero.training import lexicon_for
    cfg = checkpoint_config(load_checkpoint(checkpoint))
    words = lexicon_for(cfg).words
    _STATE.update(words=words, particles=SearchConfig(**asdict(cfg.search)).particles,
                  static=QuackleEngine(words))


def _game(seed):
    from rackzero.features import belief_summary, encode_record
    from rackzero.game import Game, counts, used_tiles
    from rackzero.search import shortlist
    st = _STATE
    game = Game(st["words"], particles=st["particles"], rng=np.random.default_rng([seed, 1]),
                movegen="quackle")
    records, rows = [], []
    try:
        info = game.reset(seed=int(seed % 2**31))
        for ply in range(200):
            obs = info.observation
            player = int(obs["player"])
            legal = game.legal_moves()
            ranked = st["static"].rank_legal(obs, legal)
            chosen = ranked[0][0]
            equity = dict(ranked)
            keep = list(shortlist(legal, K, obs, "mixed"))
            if legal[chosen] not in keep:
                drop = min((i for i, m in enumerate(keep) if m.move.kind == "place"),
                           key=lambda i: keep[i].score)
                keep[drop] = legal[chosen]
            index = {id(m): i for i, m in enumerate(legal)}
            cand_equity = np.full(K, np.nan, dtype=np.float32)
            for j, m in enumerate(keep):
                cand_equity[j] = equity.get(index[id(m)], np.nan)
            records.append(encode_record(info, tuple(keep), belief_summary(info, game.belief), K))
            opp = counts("".join(str(t.letter()) for t in game._env._rack(1 - player)))
            rows.append(dict(
                game=seed, ply=ply, player=player,
                chosen=next(j for j, m in enumerate(keep) if m is legal[chosen]),
                cand_equity=cand_equity, legal_n=len(legal),
                max_score=max(m.score for m in legal),
                bingos=sum(1 for m in legal if m.move.kind == "place"
                           and int(used_tiles(obs, m.move).sum()) == 7),
                opp_rack=opp.astype(np.int8)))
            info, terminal, truncated = game.step(legal[chosen].move)
            if terminal or truncated:
                break
        scores = game.scores
    finally:
        game.close()
    for row in rows:
        p = row["player"]
        spread = int(scores[p] - scores[1 - p])
        row["final_spread"] = spread
        row["win"] = 1.0 if spread > 0 else 0.5 if spread == 0 else 0.0
    return records, rows


def _chunk(task):
    from rackzero.features import stack_records
    seeds, path = task
    records, rows = [], []
    for seed in seeds:
        try:
            r, w = _game(int(seed))
        except Exception as exc:   # one bad game must not lose the chunk
            print(f"game {seed} failed: {exc!r}", flush=True)
            continue
        records += r
        rows += w
    batch = stack_records(records)
    labels = {k: np.stack([np.asarray(row[k]) for row in rows]) for k in rows[0]}
    np.savez_compressed(path, **{f"rec_{k}": v for k, v in batch.items()},
                        **{f"lab_{k}": v for k, v in labels.items()})
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="results/checkpoints/corvid-it50.pt",
                   help="only for the lexicon and particle count")
    p.add_argument("--games", type=int, default=4400)
    p.add_argument("--per-chunk", type=int, default=50)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=900000)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    seeds = np.arange(a.seed, a.seed + a.games)
    tasks = [(seeds[i:i + a.per_chunk], out / f"part{i // a.per_chunk:04d}.npz")
             for i in range(0, a.games, a.per_chunk)]
    tasks = [t for t in tasks if not t[1].exists()]   # resumable
    start, total = time.time(), 0
    with get_context("spawn").Pool(a.workers, _init, (a.checkpoint,)) as pool:
        for done, n in enumerate(pool.imap_unordered(_chunk, tasks), 1):
            total += n
            print(f"{done}/{len(tasks)} chunks, {total} positions ({time.time() - start:.0f}s)", flush=True)
    print(f"wrote {out}: {total} positions")


if __name__ == "__main__":
    main()

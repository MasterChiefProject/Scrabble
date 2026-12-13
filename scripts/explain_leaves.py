"""Did Corvid rediscover leave values? Exchange-probe of the Q head against MAGPIE's leaves.

In a position with tiles in the bag, every exchange leaves the board unchanged, so the
difference in Q (expected final spread) between two exchanges is the network's valuation
of the two kept leaves (plus the small effect of which tiles go back in the bag). We
compare these, within each position, to MAGPIE's NWLWOW24 leave table (MAGPIE was never
used in Corvid's training).

Positions: Corvid (--position-checkpoint) self-play to a random ply, kept if the bag holds
>= --min-bag tiles. The same positions are probed with every checkpoint in --checkpoints,
a randomly initialised network of the same architecture (control) and the hand leave
formula in Corvid's shortlist (control).

  python scripts/explain_leaves.py --positions 300 --output results/explain/leaves.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

RUN = "runs/tdxwin-20261127-170251/checkpoints"
VOWELS = set("AEIOU")


def load_leaves(path):
    table = {}
    for line in open(path):
        k, v = line.rstrip("\n").split(",")
        table["".join(sorted(k))] = float(v)
    table[""] = 0.0
    return table


def canon(letters):
    return "".join(sorted(letters))


def formula(leave):
    """Corvid's shortlist leave heuristic: 5*blank + 2*S - 0.5*points - |v - c| - duplicates."""
    from rackzero.game import POINTS
    pts = sum(0 if ch == "?" else int(POINTS[ord(ch) - 65]) for ch in leave)
    v = sum(ch in VOWELS for ch in leave)
    c = sum(ch not in VOWELS and ch != "?" for ch in leave)
    dupes = sum(max(leave.count(ch) - 1, 0) for ch in set(leave) if ch != "?")
    return 5 * leave.count("?") + 2 * leave.count("S") - 0.5 * pts - abs(v - c) - dupes


def evaluator(path, random_init=False):
    import torch
    torch.set_num_threads(4)
    from rackzero.checkpoints import checkpoint_config, load_checkpoint, model_from_checkpoint
    from rackzero.models.networks import NetworkEvaluator
    ck = load_checkpoint(path)
    model = model_from_checkpoint(ck, "best_model")
    if random_init:
        torch.manual_seed(0)
        for m in model.modules():
            if hasattr(m, "reset_parameters") and m is not model:
                m.reset_parameters()
    return NetworkEvaluator(model).eval(), checkpoint_config(ck)


def positions(path, n, min_bag, seed, max_ply):
    from rackzero.game import Game, Simulator, letters
    from rackzero.search import Search, SearchConfig
    from rackzero.training import lexicon_for
    net, cfg = evaluator(path)
    words = lexicon_for(cfg).words
    sim = Simulator(words)
    search_cfg = replace(SearchConfig(**asdict(cfg.search)), root_selection="q",
                         q_prior_weight=1.0, root_noise_fraction=0.0)
    out, k = [], 0
    while len(out) < n:
        s = seed + 7919 * k
        k += 1
        rng = np.random.default_rng(s)
        game = Game(words, particles=search_cfg.particles, rng=np.random.default_rng(s + 1), movegen="fast")
        try:
            game.reset(seed=int(s % 2**31))
            search = Search(sim, net, search_cfg, rng)
            ok = True
            for _ in range(int(rng.integers(2, max_ply + 1))):
                r = search.run(game.information(), moves=game.legal_moves(), belief=game.belief)
                _, term, trunc = game.step(r.moves[int(r.selected)].move)
                if term or trunc:
                    ok = False
                    break
            info = game.information()
            if not ok or int(info.observation["bag_size"]) < min_bag:
                continue
            rack = letters(np.asarray(info.observation["rack"]))
            if len(rack) < 7:
                continue
            out.append((s, info, rack))
        finally:
            game.close()
    return out


def exchange_moves(rack):
    from scrabble_gym.environment import Move, ScoredMove
    kept = {}
    for r in range(1, len(rack) + 1):          # r = tiles thrown back
        for idx in combinations(range(len(rack)), r):
            thrown = canon(rack[i] for i in idx)
            keep = canon(rack[i] for i in range(len(rack)) if i not in idx)
            kept.setdefault(keep, thrown)
    keeps = sorted(kept)
    return keeps, tuple(ScoredMove(Move(kind="exchange", exchange=kept[k]), 0) for k in keeps)


def within(xs, ys):
    """Pooled within-position Pearson/Spearman and slope; per-position median Spearman."""
    def rank(a):
        order = np.argsort(a, kind="mergesort")
        r = np.empty(len(a))
        r[order] = np.arange(len(a))
        for v in np.unique(a):                      # average ties
            m = a == v
            r[m] = r[m].mean()
        return r

    def pearsonr(a, b):
        return (float(np.corrcoef(a, b)[0, 1]),)

    def spearmanr(a, b):
        return pearsonr(rank(np.asarray(a)), rank(np.asarray(b)))

    cx = np.concatenate([x - x.mean() for x in xs])
    cy = np.concatenate([y - y.mean() for y in ys])
    per = [spearmanr(x, y)[0] for x, y in zip(xs, ys) if np.std(x) > 0 and np.std(y) > 0]
    slope = float((cx @ cy) / (cx @ cx)) if cx @ cx > 0 else float("nan")
    return {"pearson": float(pearsonr(cx, cy)[0]), "spearman": float(spearmanr(cx, cy)[0]),
            "median_position_spearman": float(np.median(per)), "slope_q_per_leave_point": slope,
            "n_positions": len(xs), "n_pairs": int(len(cx))}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--positions", type=int, default=300)
    p.add_argument("--min-bag", type=int, default=20)
    p.add_argument("--max-ply", type=int, default=16)
    p.add_argument("--seed", type=int, default=123000)
    p.add_argument("--position-checkpoint", default=f"{RUN}/iteration_0050.pt")
    p.add_argument("--checkpoints", nargs="+", type=int, default=[5, 10, 15, 25, 50, 75, 100])
    p.add_argument("--leaves", default="results/explain/NWLWOW24_magpie_leaves.csv")
    p.add_argument("--output", required=True)
    args = p.parse_args()

    table = load_leaves(args.leaves)
    pos = positions(args.position_checkpoint, args.positions, args.min_bag, args.seed, args.max_ply)
    print(f"{len(pos)} positions", flush=True)
    items, keeps_all, magpie = [], [], []
    for s, info, rack in pos:
        keeps, moves = exchange_moves(rack)
        items.append((info, moves))
        keeps_all.append(keeps)
        magpie.append(np.array([table[k] for k in keeps]))

    results = {"positions": len(pos), "min_bag": args.min_bag, "arms": {}}
    hand = [np.array([formula(k) for k in keeps]) for keeps in keeps_all]
    results["arms"]["hand formula (shortlist)"] = within(hand, magpie)

    def probe(net):
        qs = []
        for i in range(0, len(items), 32):
            for _, q in net.predict_q_many(items[i:i + 32]):
                qs.append(np.asarray(q) * 100)
        return qs

    arms = [(f"iteration {c}", f"{RUN}/iteration_{c:04d}.pt", False) for c in args.checkpoints]
    arms.insert(0, ("random init (control)", f"{RUN}/iteration_{args.checkpoints[-1]:04d}.pt", True))
    examples = {}
    for name, path, rnd in arms:
        net, _ = evaluator(path, random_init=rnd)
        qs = probe(net)
        results["arms"][name] = within(qs, magpie)
        print(name, results["arms"][name], flush=True)
        if name == f"iteration {args.checkpoints[-1]}" or name == "iteration 50":
            # Implied leave value relative to keeping nothing, averaged per leave over positions.
            agg = {}
            for keeps, q in zip(keeps_all, qs):
                base = q[keeps.index("")] if "" in keeps else q.mean()
                for k, v in zip(keeps, q):
                    agg.setdefault(k, []).append(v - base)
            top = sorted(((np.mean(v), k, len(v)) for k, v in agg.items() if len(v) >= 5), reverse=True)
            examples[name] = {"best": [(k, round(float(m), 1), round(table[k], 1), n) for m, k, n in top[:15]],
                              "worst": [(k, round(float(m), 1), round(table[k], 1), n) for m, k, n in top[-15:]]}
    results["examples (leave, corvid implied vs keep-nothing, magpie, n)"] = examples
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(results, indent=1))
    print(json.dumps(results["arms"], indent=1))


if __name__ == "__main__":
    main()

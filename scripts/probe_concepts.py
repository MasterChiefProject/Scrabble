"""Concept probes across training (the "what-when-where" study of McGrath et al. 2022, for Corvid).

Reads the fixed probe dataset (scripts/probe_dataset.py), computes concept labels from
the stored positions, runs each checkpoint over the same positions with hooks on every
stage of the network, and fits linear probes from each stage's activations to each
concept. Positions are split by game: 70% train, 10% validation (ridge strength), 20% test.

Probe points: ctx (rack, belief and global encoders), stem and block1-4 (15x15x32 maps,
average-pooled to 5x5 cells plus the board-wide max and mean: 864 features), latent,
value (the value trunk). Controls: the same probes on a randomly initialised network
("random" checkpoint), on the raw input ("input"), and a Gaussian random target.

Probes are ridge regressions (closed form, all concepts at once; McGrath et al. used L1
probes). Reported on the test split: r2 for every concept; for binary concepts also
s = 2 * balanced accuracy - 1 (0 = chance, 1 = perfect).

  python scripts/probe_concepts.py --data runs/probe/data --checkpoints 5,10,...,100 \\
      --output runs/probe/probes.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
RUN = os.environ.get("CORVID_RUN", "runs/tdxwin-20261127-170251/checkpoints")   # iteration_XXXX.pt files
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ?"
VOWELS = [0, 4, 8, 14, 20]
ALPHAS = (1e-1, 1e0, 1e1, 1e2, 1e3, 1e4)


def load_net(path):
    """A network from a checkpoint or a weight snapshot (snapshots lack optimizer state)."""
    import torch
    from rackzero.models.networks import build_model
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = build_model(ck["model_config"])
    net.load_state_dict(ck["best_model"])
    return net.eval()


def load(data_dir):
    parts = [np.load(p) for p in sorted(glob.glob(f"{data_dir}/part*.npz"))]
    rec = {k[4:]: np.concatenate([p[k] for p in parts]) for k in parts[0].files if k.startswith("rec_")}
    lab = {k[4:]: np.concatenate([p[k] for p in parts]) for k in parts[0].files if k.startswith("lab_")}
    return rec, lab


def _key(counts):
    return "?" * int(counts[26]) + "".join(LETTERS[i] * int(counts[i]) for i in range(26))


def concepts(rec, lab, leaves_csv):
    """Concept name -> (values, binary?). Computed from the position, never from a network."""
    from rackzero.features import record_moves
    from rackzero.game import used_tiles
    from rackzero.models.networks import premium_planes
    leave_value = {}
    with open(leaves_csv) as f:
        for line in f:
            k, v = line.rstrip("\n").split(",")
            leave_value[k] = float(v)
    leave_value[""] = 0.0
    n = len(lab["game"])
    rack = rec["rack"].astype(np.int64)
    unseen = rec["unseen"].astype(np.int64)
    board = rec["board"].reshape(n, 15, 15)
    opp = lab["opp_rack"].astype(np.int64)
    scal = rec["scalars"]
    tws = np.argwhere(premium_planes()[3] > 0)   # DL, TL, DW, TW planes

    leave_val, leave_len, chosen_score, chosen_tiles = (np.zeros(n) for _ in range(4))
    for i in range(n):
        one = {k: v[i] for k, v in rec.items()}
        moves = record_moves(one)
        m = moves[int(lab["chosen"][i])]
        obs = {"rack": rack[i], "board": board[i], "board_blanks": rec["blanks"][i].reshape(15, 15)}
        left = rack[i] - used_tiles(obs, m.move)
        leave_val[i] = leave_value.get(_key(left), np.nan)
        leave_len[i] = left.sum()
        chosen_score[i] = m.score
        chosen_tiles[i] = rack[i].sum() - left.sum()

    occupied = board > 0
    open_tws = np.zeros(n)
    for r, c in tws:
        empty = ~occupied[:, r, c]
        near = (occupied[:, r, max(0, c - 7):c + 8].any(1) | occupied[:, max(0, r - 7):r + 8, c].any(1))
        open_tws += empty & near
    # next position in the same game = the opponent's turn after Quackle's move
    same_next = np.r_[lab["game"][1:] == lab["game"][:-1], False]
    opp_reply = np.where(same_next, np.r_[lab["max_score"][1:], 0], np.nan)
    opp_bingo_next = np.where(same_next, np.r_[lab["bingos"][1:] > 0, False], np.nan)
    tiles_unseen = np.maximum(unseen.sum(1), 1)

    c = {
        # rack (partly network input: a probe from ctx should find these easily)
        "rack_vowels": (rack[:, VOWELS].sum(1), False),
        "rack_blank": (rack[:, 26] > 0, True),
        "rack_S": (rack[:, 18] > 0, True),
        "rack_duplicates": (np.clip(rack[:, :26] - 1, 0, None).sum(1), False),
        "rack_Q_no_U": ((rack[:, 16] > 0) & (rack[:, 20] == 0), True),
        # leave of Quackle's pick, valued by MAGPIE's table (human-tuned knowledge)
        "leave_value_magpie": (leave_val, False),
        "leave_length": (leave_len, False),
        # board
        "tiles_on_board": (occupied.sum((1, 2)), False),
        "open_tws": (open_tws, False),
        "best_score_available": (lab["max_score"], False),
        "bingo_available": (lab["bingos"] > 0, True),
        "log_legal_moves": (np.log1p(lab["legal_n"]), False),
        "quackle_pick_score": (chosen_score, False),
        "quackle_pick_tiles": (chosen_tiles, False),
        # game state
        "score_diff": (scal[:, 0] - scal[:, 1], False),
        "bag_size": (scal[:, 2], False),
        "unseen_vowel_frac": (unseen[:, VOWELS].sum(1) / tiles_unseen, False),
        "unseen_blanks": (unseen[:, 26], False),
        "unseen_S": (unseen[:, 18], False),
        # hidden information (true opponent rack; the network sees only the belief)
        "opp_has_blank": (opp[:, 26] > 0, True),
        "opp_has_S": (opp[:, 18] > 0, True),
        "opp_vowels": (opp[:, VOWELS].sum(1), False),
        # look-ahead: the opponent's options after Quackle's move
        "opp_best_reply": (opp_reply, False),
        "opp_bingo_next": (opp_bingo_next, True),
        # outcome
        "final_spread": (lab["final_spread"], False),
        "win": (lab["win"] > 0.5, True),
        # control
        "random_target": (np.random.default_rng(0).standard_normal(n), False),
    }
    return {k: (np.asarray(v, dtype=np.float64), b) for k, (v, b) in c.items()}


def _pool_map(x):
    """[B, 32, 15, 15] -> [B, 864]: 5x5 average-pooled cells, board max and mean."""
    import torch.nn.functional as F
    cells = F.avg_pool2d(x, 3).flatten(1)
    return np.concatenate([cells.numpy(), x.amax((2, 3)).numpy(), x.mean((2, 3)).numpy()], 1)


def activations(net, rec, chunk=2048):
    import torch
    from rackzero.features import to_tensors
    store, feats = {}, {}
    hooks = [
        net.stem_norm.register_forward_hook(lambda m, i, o: store.__setitem__("stem", o.relu())),
        net.latent.register_forward_hook(lambda m, i, o: store.__setitem__("latent", o)),
        net.value_trunk.register_forward_hook(lambda m, i, o: store.__setitem__("value", o)),
    ]
    for b, block in enumerate(net.blocks):
        hooks.append(block.register_forward_hook(
            lambda m, i, o, b=b: store.__setitem__(f"block{b + 1}", o)))
    for name in ("rack_encoder", "belief_encoder", "global_encoder"):
        hooks.append(getattr(net, name).register_forward_hook(
            lambda m, i, o, name=name: store.__setitem__(name, o)))
    n = len(rec["board"])
    with torch.no_grad():
        for s in range(0, n, chunk):
            batch = to_tensors({k: v[s:s + chunk] for k, v in rec.items()}, "cpu")
            out = net(batch, policy=False)
            parts = {
                "ctx": np.concatenate([store[k].numpy() for k in
                                       ("rack_encoder", "belief_encoder", "global_encoder")], 1),
                "stem": _pool_map(store["stem"]),
                **{f"block{b}": _pool_map(store[f"block{b}"]) for b in range(1, len(net.blocks) + 1)},
                "latent": store["latent"].numpy(),
                "value": store["value"].numpy(),
                "head_value": out["value"].numpy()[:, None],
                "head_margin": out["margin"].numpy()[:, None],
            }
            for k, v in parts.items():
                feats.setdefault(k, []).append(v.astype(np.float32))
    for h in hooks:
        h.remove()
    return {k: np.concatenate(v) for k, v in feats.items()}


def input_features(rec):
    """The raw input, pooled like the maps: the control probe."""
    import torch
    n = len(rec["board"])
    board = torch.from_numpy(rec["board"].astype(np.int64)).clamp(0, 26)
    planes = torch.nn.functional.one_hot(board, 27)[..., 1:].float()
    planes = torch.cat((planes, torch.from_numpy(rec["blanks"]).float().unsqueeze(-1)), -1)
    planes = planes.reshape(n, 15, 15, 27).permute(0, 3, 1, 2)
    cells = torch.nn.functional.avg_pool2d(planes, 3).flatten(1).numpy()
    return np.concatenate([cells, rec["rack"], rec["unseen"], rec["belief"], rec["scalars"]], 1).astype(np.float32)


def ridge(X, Y, splits):
    """Closed-form ridge for many targets; alpha per target by validation r2. Returns test r2, preds."""
    tr, va, te = splits
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Z = (X - mu) / sd
    ym = np.nanmean(Y[tr], 0)
    U, S, Vt = np.linalg.svd(Z[tr].astype(np.float64), full_matrices=False)
    Ytr = np.nan_to_num(Y[tr] - ym)       # NaN labels (e.g. last ply) contribute nothing
    UtY = U.T @ Ytr
    best_r2 = np.full(Y.shape[1], -np.inf)
    best_pred = np.zeros((len(te), Y.shape[1]))
    for a in ALPHAS:
        W = Vt.T @ ((S / (S ** 2 + a))[:, None] * UtY)
        pv, pt = Z[va] @ W + ym, Z[te] @ W + ym
        r2v = _r2(Y[va], pv)
        better = r2v > best_r2
        best_r2[better] = r2v[better]
        best_pred[:, better] = pt[:, better]
    return _r2(Y[te], best_pred), best_pred


def _r2(y, p):
    ok = ~np.isnan(y)
    out = np.zeros(y.shape[1])
    for j in range(y.shape[1]):
        yj, pj = y[ok[:, j], j], p[ok[:, j], j]
        out[j] = 1 - ((yj - pj) ** 2).sum() / max(((yj - yj.mean()) ** 2).sum(), 1e-12)
    return out


def _s(y, p):
    ok = ~np.isnan(y)
    y, p = y[ok] > 0.5, p[ok]
    if y.all() or (~y).all():
        return float("nan")
    t = 0.5 * (p[y].mean() + p[~y].mean())
    return float((p[y] > t).mean() + (p[~y] <= t).mean() - 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="runs/probe/data")
    p.add_argument("--checkpoints", default="5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100")
    p.add_argument("--leaves", default="results/explain/NWLWOW24_magpie_leaves.csv")
    p.add_argument("--extra-checkpoints", default="", help="comma list of checkpoint paths (early snapshots)")
    p.add_argument("--skip-controls", action="store_true", help="no raw-input or random-network rows")
    p.add_argument("--max-positions", type=int, default=0)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    import torch
    torch.set_num_threads(8)
    from rackzero.checkpoints import load_checkpoint, model_from_checkpoint
    from rackzero.models.networks import build_model

    t0 = time.time()
    rec, lab = load(a.data)
    if a.max_positions:
        rec = {k: v[:a.max_positions] for k, v in rec.items()}
        lab = {k: v[:a.max_positions] for k, v in lab.items()}
    con = concepts(rec, lab, a.leaves)
    names = list(con)
    Y = np.stack([con[k][0] for k in names], 1)
    games = np.unique(lab["game"])
    rng = np.random.default_rng(0)
    rng.shuffle(games)
    g_tr, g_va = set(games[:int(.7 * len(games))]), set(games[int(.7 * len(games)):int(.8 * len(games))])
    where = np.array([0 if g in g_tr else 1 if g in g_va else 2 for g in lab["game"]])
    splits = tuple(np.flatnonzero(where == s) for s in range(3))
    print(f"{len(where)} positions, {len(games)} games, {len(names)} concepts ({time.time() - t0:.0f}s)", flush=True)

    out = open(a.output, "a")

    def report(ckpt, layer, X):
        r2, pred = ridge(X, Y, splits)
        te = splits[2]
        for j, name in enumerate(names):
            row = {"checkpoint": ckpt, "layer": layer, "concept": name, "r2": round(float(r2[j]), 4)}
            if con[name][1]:
                row["s"] = round(_s(Y[te, j], pred[:, j]), 4)
            out.write(json.dumps(row) + "\n")
        out.flush()

    plan = []
    if not a.skip_controls:
        report("input", "input", input_features(rec))
        first = load_checkpoint(f"{RUN}/iteration_0005.pt")
        torch.manual_seed(0)
        plan = [("random", build_model(first["model_config"]).eval())]
    plan += [(int(c), None) for c in a.checkpoints.split(",") if c]
    plan += [(path, None) for path in a.extra_checkpoints.split(",") if path]
    for ckpt, net in plan:
        if net is None:
            path = ckpt if isinstance(ckpt, str) else f"{RUN}/iteration_{ckpt:04d}.pt"
            net = load_net(path)
        feats = activations(net, rec)
        for layer, X in feats.items():
            report(ckpt, layer, X)
        print(f"checkpoint {ckpt} done ({time.time() - t0:.0f}s)", flush=True)
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()

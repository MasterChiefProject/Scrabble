"""Knowledge-extraction steps 4-6 on the fixed probe dataset (see scripts/probe_concepts.py).

style   Style over training (the chess paper's opening-evolution analysis): every checkpoint
        picks its argmax-Q move on the same positions; report tiles played, exchange rate,
        leave length, keeping S / blank when held, points given up vs the best score
        available, agreement with Quackle's pick, and MAGPIE's value of the kept leave.
value   The value and margin heads regressed on concepts per checkpoint (the chess paper's
        piece-value analysis): standardized concepts, least squares; weights over training.
nmf     Unsupervised: non-negative matrix factorisation of each residual block's 15x15x32
        activations (channels x squares), and how each factor's square map lines up with
        board features (occupied, premium squares, anchors).

  python scripts/probe_extras.py style value nmf --output runs/probe/extras.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_concepts as pc  # noqa: E402

VALUE_CONCEPTS = ["score_diff", "bag_size", "rack_blank", "rack_S", "rack_vowels", "rack_duplicates",
                  "rack_Q_no_U", "unseen_blanks", "unseen_S", "unseen_vowel_frac", "best_score_available",
                  "bingo_available", "open_tws", "tiles_on_board"]


def candidate_table(rec, leaves_csv):
    """Per position and candidate: tiles played, kind, leave length, kept S / blank, MAGPIE leave value."""
    from rackzero.features import record_moves
    from rackzero.game import used_tiles
    leave_value = {"": 0.0}
    with open(leaves_csv) as f:
        for line in f:
            k, v = line.rstrip("\n").split(",")
            leave_value[k] = float(v)
    n, k = rec["cand_kind"].shape
    out = {name: np.full((n, k), np.nan) for name in ("tiles", "leave_len", "keep_S", "keep_blank", "leave_magpie")}
    rack = rec["rack"].astype(np.int64)
    board = rec["board"].reshape(n, 15, 15)
    for i in range(n):
        one = {key: v[i] for key, v in rec.items()}
        obs = {"rack": rack[i], "board": board[i], "board_blanks": rec["blanks"][i].reshape(15, 15)}
        for j, m in enumerate(record_moves(one)):
            left = rack[i] - used_tiles(obs, m.move)
            out["tiles"][i, j] = 0 if m.move.kind != "place" else rack[i].sum() - left.sum()
            out["leave_len"][i, j] = left.sum()
            out["keep_S"][i, j] = left[18] > 0
            out["keep_blank"][i, j] = left[26] > 0
            out["leave_magpie"][i, j] = leave_value.get(pc._key(left), np.nan)
    return out


def q_picks(net, rec, chunk=2048):
    import torch
    from rackzero.features import to_tensors
    picks, value, margin = [], [], []
    # Candidates are stored in Quackle's preference order, so ties (an untrained network's
    # Q is nearly flat) are broken at random, never by position.
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for s in range(0, len(rec["board"]), chunk):
            out = net(to_tensors({k: v[s:s + chunk] for k, v in rec.items()}, "cpu"))
            q = out["q"].double()
            q = q + 1e-9 * torch.rand(q.shape, generator=gen, dtype=torch.float64)
            mask = torch.from_numpy(rec["cand_mask"][s:s + chunk])
            picks.append(q.masked_fill(~mask, -1e9).argmax(1).numpy())
            value.append(out["value"].numpy())
            margin.append(out["margin"].numpy())
    return np.concatenate(picks), np.concatenate(value), np.concatenate(margin)


def style_row(pick, rec, lab, table):
    n = len(pick)
    idx = (np.arange(n), pick)
    kind = rec["cand_kind"][idx]
    score = rec["cand_score"][idx].astype(np.float64)
    has_S, has_blank = rec["rack"][:, 18] > 0, rec["rack"][:, 26] > 0
    return {
        "tiles_played": float(np.nanmean(table["tiles"][idx][kind == 0])),
        "exchange_rate": float((kind == 1).mean()),
        "pass_rate": float((kind == 2).mean()),
        "leave_length": float(np.nanmean(table["leave_len"][idx])),
        "keep_S_when_held": float(np.nanmean(table["keep_S"][idx][has_S])),
        "keep_blank_when_held": float(np.nanmean(table["keep_blank"][idx][has_blank])),
        "points_below_best": float(np.mean(lab["max_score"] - score)),
        "pick_score": float(score.mean()),
        "agree_quackle": float((pick == lab["chosen"]).mean()),
        "leave_magpie": float(np.nanmean(table["leave_magpie"][idx])),
    }


def value_row(y, con, rows):
    X = np.stack([con[c][0][rows] for c in VALUE_CONCEPTS], 1)
    ok = ~np.isnan(X).any(1)
    X, y = X[ok], y[rows][ok]
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    A = np.c_[Z, np.ones(len(Z))]
    w, *_ = np.linalg.lstsq(A, y, rcond=None)
    r2 = 1 - ((A @ w - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return {"r2": float(r2), "weights": {c: float(v) for c, v in zip(VALUE_CONCEPTS, w[:-1])}}


def nmf(V, k, iters=200, seed=0):
    """Plain multiplicative-update NMF, V ~ W H (V nonnegative)."""
    rng = np.random.default_rng(seed)
    W = rng.random((V.shape[0], k)) + 0.1
    H = rng.random((k, V.shape[1])) + 0.1
    for _ in range(iters):
        H *= (W.T @ V) / (W.T @ W @ H + 1e-9)
        W *= (V @ H.T) / (W @ H @ H.T + 1e-9)
    err = np.linalg.norm(V - W @ H) / np.linalg.norm(V)
    return W, H, float(err)


def nmf_rows(net, rec, sample, k=8):
    """Per block: factors over channels; each factor's mean square map, correlated with board features."""
    import torch
    from rackzero.features import to_tensors
    from rackzero.models.networks import premium_planes
    store = {}
    hooks = [b.register_forward_hook(lambda m, i, o, j=j: store.__setitem__(j, o))
             for j, b in enumerate(net.blocks)]
    sub = {key: v[sample] for key, v in rec.items()}
    with torch.no_grad():
        net(to_tensors(sub, "cpu"), policy=False)
    for h in hooks:
        h.remove()
    board = sub["board"].reshape(-1, 15, 15) > 0
    occupied = board.astype(np.float64)
    neigh = np.zeros_like(occupied)
    neigh[:, 1:, :] += occupied[:, :-1, :]; neigh[:, :-1, :] += occupied[:, 1:, :]
    neigh[:, :, 1:] += occupied[:, :, :-1]; neigh[:, :, :-1] += occupied[:, :, 1:]
    anchor = ((neigh > 0) & ~board).astype(np.float64)
    prem = premium_planes()
    features = {"occupied": occupied, "anchor": anchor}
    rows = []
    for j in sorted(store):
        x = store[j].numpy()                                     # [B, C, 15, 15]
        B, C = x.shape[:2]
        V = x.transpose(0, 2, 3, 1).reshape(-1, C)               # (B*225) x C
        W, H, err = nmf(V.T.astype(np.float64), k)              # channels x factors? use V.T = C x N
        # W: C x k (channel loadings), H: k x (B*225) (factor activity per square)
        act = H.reshape(k, B, 15, 15)
        row = {"block": j + 1, "error": err, "factors": []}
        for f in range(k):
            a = act[f]
            corr = {name: float(np.corrcoef(a.ravel(), v.ravel())[0, 1]) for name, v in features.items()}
            mean_map = a.mean(0)
            for p, name in enumerate(("DL", "TL", "DW", "TW")):
                corr[f"premium_{name}"] = float(np.corrcoef(mean_map.ravel(), prem[p].ravel())[0, 1])
            row["factors"].append({"share": float(a.mean() / act.mean(0).sum() if act.mean() else 0),
                                   "corr": corr, "map": np.round(mean_map, 3).tolist()})
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("steps", nargs="+", choices=["style", "value", "nmf"])
    p.add_argument("--data", default="runs/probe/data")
    p.add_argument("--checkpoints", default="5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100")
    p.add_argument("--extra-checkpoints", default="", help="comma list of checkpoint paths (e.g. early snapshots)")
    p.add_argument("--positions", type=int, default=30000)
    p.add_argument("--leaves", default="results/explain/NWLWOW24_magpie_leaves.csv")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    import torch
    torch.set_num_threads(int(__import__("os").environ.get("PROBE_THREADS", "8")))
    from rackzero.checkpoints import load_checkpoint, model_from_checkpoint
    from rackzero.models.networks import build_model

    t0 = time.time()
    rec, lab = pc.load(a.data)
    rng = np.random.default_rng(1)
    rows = np.sort(rng.choice(len(lab["game"]), size=min(a.positions, len(lab["game"])), replace=False))
    rec = {k: v[rows] for k, v in rec.items()}
    lab = {k: v[rows] for k, v in lab.items()}
    con = pc.concepts(rec, lab, a.leaves)
    table = candidate_table(rec, a.leaves) if "style" in a.steps else None
    print(f"{len(rows)} positions ready ({time.time() - t0:.0f}s)", flush=True)
    result = {"positions": int(len(rows)), "quackle_style": None, "checkpoints": {}}
    if table is not None:
        result["quackle_style"] = style_row(lab["chosen"], rec, lab, table)
    first = load_checkpoint(f"{pc.RUN}/iteration_0005.pt")
    torch.manual_seed(0)
    plan = [("random", build_model(first["model_config"]).eval())]
    plan += [(int(c), None) for c in a.checkpoints.split(",") if c]
    plan += [(path, None) for path in a.extra_checkpoints.split(",") if path]
    everything = np.arange(len(rows))
    for name, net in plan:
        if net is None:
            path = name if isinstance(name, str) else f"{pc.RUN}/iteration_{name:04d}.pt"
            net = pc.load_net(path)
        entry = {}
        if "style" in a.steps or "value" in a.steps:
            pick, value, margin = q_picks(net, rec)
            if "style" in a.steps:
                entry["style"] = style_row(pick, rec, lab, table)
            if "value" in a.steps:
                entry["value"] = value_row(np.arctanh(np.clip(value, -0.999, 0.999)), con, everything)
                entry["margin"] = value_row(margin, con, everything)
        if "nmf" in a.steps and name in ("random", 5, 50, 100):
            entry["nmf"] = nmf_rows(net, rec, np.arange(min(1000, len(rows))))
        result["checkpoints"][str(name)] = entry
        print(f"{name} done ({time.time() - t0:.0f}s)", flush=True)
        Path(a.output).write_text(json.dumps(result))
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()

"""How noisy are Corvid's TD(lambda) Q targets, and how much can cheaper corrections remove?

Plays self-play games with a checkpoint's own self-play settings (CPU workers) and keeps
the inputs of every game's TD target (spreads, movers, Q of the played move, draw luck
per ply, final scores). Then compares target variants by the spread of
G_i - 100 * Q_i (target minus the network's own estimate for the move it played).
Variants that only subtract a zero-mean control variate are unbiased, so lower spread is
strictly better among them.

  python scripts/target_noise.py --games 2000 --workers 12 --output results/signal/noise.json
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
CK = ROOT / "runs/tdxwin-20261127-170251/checkpoints/iteration_0050.pt"


def _init(spec):
    from rackzero import workers
    workers._CONTEXT = workers.WorkerContext(spec)
    original = workers.td_lambda_targets

    def capture(spreads, players, q_taken, final_scores, lam, luck=None):
        workers._CAPTURED = dict(spreads=list(spreads), players=list(players), q=list(q_taken),
                                 scores=[float(x) for x in final_scores], luck=list(luck or []))
        return original(spreads, players, q_taken, final_scores, lam, luck)
    workers.td_lambda_targets = capture


def _play(task):
    from rackzero import workers
    workers._CAPTURED = None
    workers.play_selfplay_game(workers._CONTEXT, task)
    return workers._CAPTURED


def targets(g, lam, own=True, opp=0.0):
    """G_i in points. own: subtract the mover's draw luck at j; opp: add c * opponent's at i+1."""
    s, p, q, L = g["spreads"], g["players"], g["q"], g["luck"]
    n = len(s)
    ret = [0.0] * n
    for i in range(n - 1, -1, -1):
        j = i + 2
        if j < n and p[j] == p[i]:
            lj = (L[j] or 0.0) if own else 0.0
            later = ret[j] if q[j] is None else 100 * (q[j] - lj) + lam * (ret[j] - 100 * q[j])
            ret[i] = s[j] - s[i] + later
        else:
            ret[i] = g["scores"][p[i]] - g["scores"][1 - p[i]] - s[i]
        if opp and i + 1 < n and p[i + 1] != p[i] and L[i + 1] is not None:
            ret[i] += opp * 100 * L[i + 1]
    return ret


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--checkpoint", default=str(CK))
    ap.add_argument("--luck-samples", type=int, default=8)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    from rackzero.checkpoints import checkpoint_config, load_checkpoint, save_model_file
    from rackzero.models.networks import model_config_dict
    from rackzero.checkpoints import model_from_checkpoint
    from rackzero.training import lexicon_for
    from rackzero.workers import ModelRef, SelfPlayTask, WorkerSpec, selfplay_seed
    ck = load_checkpoint(a.checkpoint)
    cfg = checkpoint_config(ck)
    model = model_from_checkpoint(ck, "best_model")
    path = Path(a.output).with_suffix(".model.pt")
    save_model_file(path, model_config_dict(model), model.state_dict())
    spec = WorkerSpec.from_config(cfg, lexicon_for(cfg).fingerprint)
    ref = ModelRef(str(path), "probe")
    tasks = [SelfPlayTask(selfplay_seed(777, 0, i), ref, asdict(cfg.search), cfg.search.candidates,
                          cfg.max_turns, cfg.selfplay.temperature, cfg.selfplay.temperature_moves,
                          cfg.selfplay.final_temperature, 1.0, None, None, cfg.selfplay.td_lambda,
                          cfg.selfplay.explore_epsilon, True, a.luck_samples, True)
             for i in range(a.games)]
    with mp.get_context("spawn").Pool(a.workers, _init, (spec,)) as pool:
        games = [g for g in pool.imap_unordered(_play, tasks, chunksize=4) if g]
    Path(a.output).with_suffix(".games.json").write_text(json.dumps(games))
    print(f"{len(games)} games", flush=True)
    analyse(games, a.output)


def analyse(games, output):
    def resid(lam, own, opp):
        r, w = [], []
        for g in games:
            G = targets(g, lam, own, opp)
            for i, qi in enumerate(g["q"]):
                if qi is not None:
                    r.append(G[i] - 100 * qi)
        r = np.array(r)
        return r
    out = {"games": len(games)}
    base = resid(0.7, True, 0.0)
    # least-squares coefficient of the opponent-luck control variate
    xs, ys = [], []
    for g in games:
        G = targets(g, 0.7, True, 0.0)
        for i, qi in enumerate(g["q"]):
            n = len(g["q"])
            if qi is not None and i + 1 < n and g["luck"][i + 1] is not None and g["players"][i + 1] != g["players"][i]:
                xs.append(100 * g["luck"][i + 1]); ys.append(G[i] - 100 * qi)
    xs, ys = np.array(xs), np.array(ys)
    c = float(-(xs - xs.mean()) @ (ys - ys.mean()) / ((xs - xs.mean()) @ (xs - xs.mean())))
    out["opp_luck_coef_fit"] = c
    out["mean_abs_luck_points"] = float(np.mean(np.abs(xs)))
    rows = {}
    for lam in (0.0, 0.3, 0.5, 0.7, 0.9, 1.0):
        for name, own, opp in (("no luck correction", False, 0.0), ("own draw (current)", True, 0.0),
                               ("own + opponent draw", True, 1.0)):
            r = resid(lam, own, opp)
            rows[f"lambda {lam} | {name}"] = {"sd": float(r.std()), "mean": float(r.mean()), "n": int(len(r))}
    out["residual G - 100Q (points)"] = rows
    Path(output).write_text(json.dumps(out, indent=1))
    for k, v in rows.items():
        print(f"{k:42s} sd {v['sd']:6.1f}  mean {v['mean']:+5.1f}")
    print("opponent-luck coefficient (fit):", round(c, 2))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--analyse":
        analyse(json.loads(Path(sys.argv[2]).read_text()), sys.argv[3])
    else:
        main()

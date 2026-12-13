"""Step 7 of the knowledge-extraction study: concepts Corvid uses where it beats Quackle
(after Schut et al. 2025, "Bridging the Human-AI Knowledge Gap"), with causal tests.

label    Positions of the fixed probe dataset (bag >= 8) where Corvid's Q pick differs from
         Quackle's; both picks valued by --samples common-world full-game rollouts (Quackle's
         static player both sides; opponent rack uniform from the unseen tiles).
analyse  Concept vector: sparse (L1) logistic direction in Corvid's per-move embedding (the
         Q head's input) separating Corvid's right disagreements (gain >= +3) from its wrong
         ones (<= -3), on the embedding difference of the two picks. Then:
           interpretation  correlation of the concept score with move features;
           novelty         does it predict the rollout gain beyond the score, MAGPIE's leave
                           value and Quackle's equity differences (held-out partial r)?
           teachability    iteration 5 fine-tuned toward iteration 50's picks on prototype
                           positions (top 2.5% by concept salience) vs random positions:
                           held-out prototype agreement with iteration 50.
amplify  Causal test: shift every candidate's embedding along the concept (z + a |z| v)
         and value each changed pick against the original by rollouts.

  python scripts/probe_discovery.py label --output runs/probe/discovery_labels.npz
  python scripts/probe_discovery.py analyse --labels runs/probe/discovery_labels.npz --output runs/probe/discovery.json
  python scripts/probe_discovery.py amplify --labels runs/probe/discovery_labels.npz --concept runs/probe/discovery.json --output runs/probe/amplify.json
"""

from __future__ import annotations

import argparse
import copy
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_concepts as pc  # noqa: E402

CK50 = f"{pc.RUN}/iteration_0050.pt"
CK5 = f"{pc.RUN}/iteration_0005.pt"
_W = {}


# ----------------------------------------------------------------------------- rollouts
def _winit(valuer="rollout", csim_leaves="", csim_iterations=1000):
    import torch
    torch.set_num_threads(1)
    from rackzero.checkpoints import checkpoint_config, load_checkpoint
    from rackzero.game import Simulator
    from rackzero.quackle import QuackleEngine
    from rackzero.training import lexicon_for
    words = lexicon_for(checkpoint_config(load_checkpoint(CK50))).words
    _W.update(sim=Simulator(words, movegen="quackle"), static=QuackleEngine(words), valuer=valuer)
    if valuer == "csim":
        from rackzero.csim import CorvidSim
        _W["csim"] = CorvidSim(words, csim_leaves, scale=1.5, plies=2, iterations=csim_iterations)


def _values_csim(task):
    """Corvid's own two-ply simulation (its leaves x1.5, common worlds): [[mean, se], ...]
    per move, NaN if a move is not among the simulated candidates even at 150."""
    from rackzero.features import record_information
    from rackzero.quackle import move_key
    record, moves_idx, _samples, seed = task
    info, moves = record_information(record)
    obs = info.observation
    board = np.asarray(obs["board"]).reshape(15, 15)
    unseen = np.asarray(record["unseen"], dtype=np.int64)
    want = [move_key(board, moves[int(m)].move) for m in moves_idx]
    for k in (16, 48, 150):
        rows = _W["csim"].simulate(obs, unseen, candidates=k, seed=seed)
        found = {move_key(board, r["move"]): (r["mean"], r["se"]) for r in rows}
        if all(w in found for w in want):
            return np.array([found[w] for w in want])
        if len(rows) < k:
            break
    return np.full((len(moves_idx), 2), np.nan)


def _values(task):
    """Final spread (observer's view) of each move over common sampled worlds."""
    from rackzero.features import record_information
    record, moves_idx, samples, seed = task
    sim, static = _W["sim"], _W["static"]
    info, moves = record_information(record)
    unseen = np.asarray(record["unseen"], dtype=np.int64)
    opp_size = int(info.observation["opponent_rack_size"])
    rng = np.random.default_rng(seed)
    out = np.zeros((len(moves_idx), samples))
    for s in range(samples):
        tiles = np.repeat(np.arange(27), unseen)
        opp = np.bincount(rng.choice(tiles, size=opp_size, replace=False), minlength=27)
        world0 = sim.determinize(info, opp)
        roll = int(rng.integers(0, 2**63 - 1))
        for j, m in enumerate(moves_idx):
            r = np.random.default_rng(roll)
            world = sim.step(world0, moves[int(m)].move, r)
            for _ in range(80):
                if world.terminal:
                    break
                legal = sim.legal_moves(world, r)
                world = sim.step(world, legal[static.choose(world.information().observation, legal)].move, r)
            sc = world.observation["scores"]
            out[j, s] = float(sc[0] - sc[1])
    return out


_VALUER = {"valuer": "rollout", "csim_leaves": "", "csim_iterations": 1000}


def _rollout_pool(tasks, workers):
    v = _VALUER
    with get_context("spawn").Pool(workers, _winit, (v["valuer"], v["csim_leaves"], v["csim_iterations"])) as pool:
        fn = _values_csim if v["valuer"] == "csim" else _values
        return list(pool.imap(fn, tasks, chunksize=2))


# ----------------------------------------------------------------------------- network helpers
def _net(path):
    from rackzero.checkpoints import load_checkpoint, model_from_checkpoint
    return model_from_checkpoint(load_checkpoint(path), "best_model").eval()


def embeddings(net, rec, shift=None, chunk=1024):
    """Q-head inputs [N, K, D] and Q [N, K]; ``shift(z)`` optionally edits the inputs."""
    import torch
    from rackzero.features import to_tensors
    zs, qs = [], []

    def hook(module, inputs):
        z = inputs[0]
        zs.append(z.detach().numpy().copy())
        if shift is not None:
            return (shift(z),)
    h = net.q.register_forward_pre_hook(hook)
    with torch.no_grad():
        for s in range(0, len(rec["board"]), chunk):
            qs.append(net(to_tensors({k: v[s:s + chunk] for k, v in rec.items()}, "cpu"))["q"].numpy())
    h.remove()
    return np.concatenate(zs), np.concatenate(qs)


def argmax_q(q, mask, seed=0):
    rng = np.random.default_rng(seed)
    q = q.astype(np.float64) + 1e-9 * rng.random(q.shape)
    return np.where(mask, q, -1e9).argmax(1)


def l1_logistic(X, y, lam, iters=3000, lr=0.1):
    """Proximal gradient for L1-regularised logistic regression (X standardised)."""
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = X.T @ (p - y) / n
        w = w - lr * g
        w = np.sign(w) * np.maximum(np.abs(w) - lr * lam, 0)
        b -= lr * float(np.mean(p - y))
    return w, b


def balanced_acc(y, p):
    return 0.5 * (np.mean(p[y == 1] > 0.5) + np.mean(p[y == 0] <= 0.5))


# ----------------------------------------------------------------------------- stages
def label(a):
    rec, lab = pc.load(a.data)
    rng = np.random.default_rng(a.seed)
    pool = np.flatnonzero((rec["scalars"][:, 2] >= 8) & (rec["board"] > 0).any(1))
    pool = np.sort(rng.choice(pool, size=min(len(pool), 3 * a.positions), replace=False))
    sub = {k: v[pool] for k, v in rec.items()}
    _, q = embeddings(_net(CK50), sub)
    pick = argmax_q(q, sub["cand_mask"])
    differ = np.flatnonzero(pick != lab["chosen"][pool])[:a.positions]
    rows = pool[differ]
    tasks = [({k: v[r] for k, v in rec.items()}, (int(pick[i]), int(lab["chosen"][r])), a.samples, a.seed + int(r))
             for i, r in zip(differ, rows)]
    t0 = time.time()
    vals = _rollout_pool(tasks, a.workers)
    vals = np.stack(vals)
    extra = {}
    if a.valuer == "csim":                 # vals [N, 2 moves, (mean, se)]
        ok = ~np.isnan(vals).any((1, 2))
        print(f"{(~ok).sum()} positions dropped (a pick outside 150 simulated candidates)", flush=True)
        vals, rows, differ = vals[ok], rows[ok], differ[ok]
        extra = {"se_corvid": vals[:, 0, 1], "se_quackle": vals[:, 1, 1]}
        vals = vals[:, :, :1]              # means as one "sample"
    np.savez(a.output, rows=rows, corvid=pick[differ], quackle=lab["chosen"][rows],
             v_corvid=vals[:, 0], v_quackle=vals[:, 1], samples=a.samples, valuer=a.valuer, **extra)
    gain = (vals[:, 0] - vals[:, 1]).mean(1)
    print(f"{len(rows)} differing positions labelled in {time.time() - t0:.0f}s; "
          f"Corvid's pick better by {gain.mean():+.2f} +- {gain.std(ddof=1) / np.sqrt(len(gain)):.2f} pts; "
          f"right(>=3) {np.mean(gain >= 3):.2f} wrong(<=-3) {np.mean(gain <= -3):.2f}", flush=True)


def move_features(rec, leaves_csv):
    import probe_extras as px
    t = px.candidate_table(rec, leaves_csv)
    kind = rec["cand_kind"].astype(np.float64)
    return {"score": rec["cand_score"].astype(np.float64), "tiles_played": t["tiles"],
            "exchange": (kind == 1).astype(np.float64), "leave_length": t["leave_len"],
            "keep_S": t["keep_S"], "keep_blank": t["keep_blank"], "leave_magpie": t["leave_magpie"]}


def analyse(a):
    import torch
    L = np.load(a.labels)
    rec_all, lab_all = pc.load(a.data)
    rows = L["rows"]
    rec = {k: v[rows] for k, v in rec_all.items()}
    n = len(rows)
    gain = (L["v_corvid"] - L["v_quackle"]).mean(1)
    net50 = _net(CK50)
    z, q = embeddings(net50, rec)
    ic, iq = L["corvid"], L["quackle"]
    d = z[np.arange(n), ic] - z[np.arange(n), iq]
    if a.decisive == "se":   # significant either way (conservative: ignores the CRN covariance)
        thr = 2 * np.sqrt(L["se_corvid"] ** 2 + L["se_quackle"] ** 2)
    else:
        thr = np.full(n, 3.0)
    keep = np.abs(gain) >= thr
    y = (gain[keep] > 0).astype(np.float64)
    X = d[keep]
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(y))
    tr, te = perm[:int(.7 * len(y))], perm[int(.7 * len(y)):]
    best = None
    for lam in (0.003, 0.01, 0.03, 0.1):
        w, b = l1_logistic(Xs[tr], y[tr], lam)
        acc = balanced_acc(y[te], 1 / (1 + np.exp(-(Xs[te] @ w + b))))
        if best is None or acc > best[0]:
            best = (acc, lam, w, b)
    acc, lam, w, b = best
    v = w / sd                                   # direction in raw embedding space
    v_unit = v / (np.linalg.norm(v) + 1e-12)
    result = {"positions": int(n), "decisive": int(keep.sum()), "right_share": float(y.mean()),
              "mean_gain": float(gain.mean()), "lambda": lam, "heldout_balanced_acc": float(acc),
              "nonzero": int((w != 0).sum()), "dims": int(len(w)), "v": v_unit.tolist()}

    # interpretation: concept score of every candidate vs move features (fresh positions)
    sample = np.sort(rng.choice(len(lab_all["game"]), size=min(6000, len(lab_all["game"])), replace=False))
    rec_s = {k: v_[sample] for k, v_ in rec_all.items()}
    zs, _ = embeddings(net50, rec_s)
    score = zs @ v_unit
    feats = move_features(rec_s, a.leaves)
    mask = rec_s["cand_mask"]
    corr = {}
    for name, f in feats.items():
        ok = mask & ~np.isnan(f)
        sc = score - np.where(mask, score, 0).sum(1, keepdims=True) / mask.sum(1, keepdims=True)
        fc = f - np.nansum(np.where(ok, f, 0), 1, keepdims=True) / np.maximum(ok.sum(1, keepdims=True), 1)
        corr[name] = float(np.corrcoef(sc[ok], fc[ok])[0, 1])
    result["correlation_within_position"] = corr

    # novelty: does the concept predict the gain beyond score, MAGPIE leave and Quackle equity?
    fl = move_features(rec, a.leaves)
    eq = lab_all["cand_equity"][rows]
    base = np.stack([fl["score"][np.arange(n), ic] - fl["score"][np.arange(n), iq],
                     np.nan_to_num(fl["leave_magpie"][np.arange(n), ic] - fl["leave_magpie"][np.arange(n), iq]),
                     np.nan_to_num(eq[np.arange(n), ic] - eq[np.arange(n), iq])], 1)
    cscore = d @ v_unit
    half = rng.permutation(n)
    f1, f2 = half[:n // 2], half[n // 2:]
    A = np.c_[base, np.ones(n)]
    coef, *_ = np.linalg.lstsq(A[f1], gain[f1], rcond=None)
    resid = gain[f2] - A[f2] @ coef
    cfit = np.linalg.lstsq(A[f1], cscore[f1], rcond=None)[0]
    cres = cscore[f2] - A[f2] @ cfit
    result["novelty"] = {"partial_r_heldout": float(np.corrcoef(resid, cres)[0, 1]),
                         "r_gain_concept_heldout": float(np.corrcoef(gain[f2], cscore[f2])[0, 1]),
                         "r_gain_baseline_heldout": float(np.corrcoef(gain[f2], A[f2] @ coef)[0, 1]),
                         "n_heldout": int(len(f2))}

    # teachability: prototypes = top 2.5% of a pool by concept salience of iteration 50's pick
    pool = np.sort(rng.choice(len(lab_all["game"]), size=min(30000, len(lab_all["game"])), replace=False))
    rec_p = {k: v_[pool] for k, v_ in rec_all.items()}
    zp, qp = embeddings(net50, rec_p)
    mk = rec_p["cand_mask"]
    pick = argmax_q(qp, mk)
    sp = zp @ v_unit
    sal = sp[np.arange(len(pool)), pick] - np.where(mk, sp, 0).sum(1) / mk.sum(1)
    top = np.argsort(-sal)[:max(40, int(0.025 * len(pool)))]
    rng.shuffle(top)
    p_train, p_test = top[:int(.7 * len(top))], top[int(.7 * len(top)):]
    rand = rng.choice(np.setdiff1d(np.arange(len(pool)), top), size=len(p_train), replace=False)

    def agreement(net, idx):
        _, qq = embeddings(net, {k: v_[idx] for k, v_ in rec_p.items()})
        return float((argmax_q(qq, mk[idx]) == pick[idx]).mean())

    def teach(idx):
        from rackzero.features import to_tensors
        student = _net(CK5)
        student.train()
        for m in student.modules():
            if isinstance(m, torch.nn.BatchNorm2d) or isinstance(m, torch.nn.BatchNorm1d):
                m.eval()
        opt = torch.optim.Adam(student.parameters(), lr=3e-4)
        batch = to_tensors({k: v_[idx] for k, v_ in rec_p.items()}, "cpu")
        target = torch.from_numpy(pick[idx])
        for _ in range(a.teach_epochs):
            logits = student(batch)["q"].masked_fill(~batch["cand_mask"], -1e9) * 50.0
            loss = torch.nn.functional.cross_entropy(logits, target)
            opt.zero_grad(); loss.backward(); opt.step()
        return student.eval()

    s5 = _net(CK5)
    result["teachability"] = {
        "prototypes": int(len(top)), "before": agreement(s5, p_test),
        "after_prototype_training": agreement(teach(p_train), p_test),
        "after_random_training": agreement(teach(rand), p_test),
        "random_positions_before": agreement(s5, rand[:len(p_test)])}
    Path(a.output).write_text(json.dumps(result))
    print(json.dumps({k: v_ for k, v_ in result.items() if k != "v"}, indent=1))


def amplify(a):
    import torch
    L = np.load(a.labels)
    concept = json.loads(Path(a.concept).read_text())
    v = torch.tensor(concept["v"], dtype=torch.float32)
    rec_all, _ = pc.load(a.data)
    rows = L["rows"][-a.positions:]                       # the label stage's last positions
    rec = {k: x[rows] for k, x in rec_all.items()}
    net50 = _net(CK50)
    _, q0 = embeddings(net50, rec)
    base = argmax_q(q0, rec["cand_mask"])
    out = {"positions": int(len(rows)), "alphas": {}}
    for alpha in [float(x) for x in a.alphas.split(",")]:
        shift = lambda z, al=alpha: z + al * z.norm(dim=-1, keepdim=True) * v
        _, q1 = embeddings(net50, rec, shift=shift)
        new = argmax_q(q1, rec["cand_mask"])
        changed = np.flatnonzero(new != base)
        tasks = [({k: x[r] for k, x in rec_all.items()}, (int(base[i]), int(new[i])), a.samples, 777 + int(r))
                 for i, r in zip(changed, rows[changed])]
        vals = np.stack(_rollout_pool(tasks, a.workers)) if tasks else np.zeros((0, 2, 2))
        if a.valuer == "csim":
            vals = np.nan_to_num(vals[:, :, :1])   # a pick outside the candidates counts as no change
        g = (vals[:, 1] - vals[:, 0]).mean(1) if len(vals) else np.zeros(0)
        per_pos = g.sum() / len(rows)
        se = (np.r_[g, np.zeros(len(rows) - len(g))].std(ddof=1) / np.sqrt(len(rows)))
        out["alphas"][str(alpha)] = {"changed": float(len(changed) / len(rows)),
                                     "gain_per_position": float(per_pos), "se": float(se),
                                     "gain_when_changed": float(g.mean()) if len(g) else 0.0}
        print(f"alpha {alpha:+.2f}: changed {len(changed) / len(rows):.2f}, "
              f"gain per position {per_pos:+.2f} +- {se:.2f} pts", flush=True)
        Path(a.output).write_text(json.dumps(out))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["label", "analyse", "amplify"])
    p.add_argument("--data", default="runs/probe/data")
    p.add_argument("--labels", default="runs/probe/discovery_labels.npz")
    p.add_argument("--concept", default="runs/probe/discovery.json")
    p.add_argument("--leaves", default="results/explain/NWLWOW24_magpie_leaves.csv")
    p.add_argument("--positions", type=int, default=2400)
    p.add_argument("--samples", type=int, default=24)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--teach-epochs", type=int, default=60)
    p.add_argument("--alphas", default="-2,-1,1,2")
    p.add_argument("--seed", type=int, default=4242)
    p.add_argument("--output", required=True)
    p.add_argument("--valuer", choices=["rollout", "csim"], default="rollout",
                   help="value picks by Quackle-static full-game rollouts or Corvid's own simulation")
    p.add_argument("--csim-leaves", default="runs/leaves/CORVID50.csv")
    p.add_argument("--csim-iterations", type=int, default=1000)
    p.add_argument("--decisive", choices=["margin", "se"], default="margin",
                   help="decisive disagreements: |gain| >= 3 points, or >= 2 standard errors")
    a = p.parse_args()
    _VALUER.update(valuer=a.valuer, csim_leaves=str(Path(a.csim_leaves).resolve()),
                   csim_iterations=a.csim_iterations)
    import torch
    torch.set_num_threads(int(os.environ.get("PROBE_THREADS", "8")))
    {"label": label, "analyse": analyse, "amplify": amplify}[a.stage](a)


if __name__ == "__main__":
    main()

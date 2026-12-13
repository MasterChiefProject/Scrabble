"""Teacher test: can Corvid's network learn MAGPIE's mid-game move values?

``generate``: positions from the network's own self-play (Q agent, a random ply up to
--max-ply), kept when --min-bag <= bag (MAGPIE simulates there). At each position the
network's 32-move shortlist and Q values are recorded, and MAGPIE simulates
(``gs -``, --magpie-seconds of one thread) its top 100 moves. Shortlist moves that
MAGPIE simulated get its sim equity; MAGPIE's best move replaces the lowest-Q
unsimulated shortlist move when the shortlist lacks it (recorded: how often the
shortlist misses MAGPIE's pick is a finding in itself).

``train``: fine-tunes the network's Q head (whole network, small learning rate) so
that, at each position, the Q values of the simulated moves keep their mean but take
MAGPIE's equity differences (/ 100, Q's units); unsimulated candidates are anchored
to the original network's Q, and the value, margin and win heads to their original
outputs, so the change is in move ranking only. Writes a checkpoint usable anywhere
it50 is (pick_quality's ``name:checkpoint=path`` arm, evaluate.py).

  python scripts/magpie_teacher.py generate --checkpoint CK --positions 20000 \\
      --workers 16 --output runs/teacher/data
  python scripts/magpie_teacher.py train --checkpoint CK --data runs/teacher/data \\
      --output runs/teacher/ft.pt
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
_STATE = {}


def _init(checkpoint, magpie_seconds):
    import torch
    torch.set_num_threads(1)
    from rackzero.checkpoints import checkpoint_config, load_checkpoint, model_from_checkpoint
    from rackzero.evaluation import evaluation_search_config
    from rackzero.game import Simulator
    from rackzero.magpie import MagpieEngine
    from rackzero.models.networks import NetworkEvaluator
    from rackzero.search import SearchConfig
    from rackzero.training import lexicon_for
    ck = load_checkpoint(checkpoint)
    cfg = checkpoint_config(ck)
    words = lexicon_for(cfg).words
    base = evaluation_search_config(replace(SearchConfig(**asdict(cfg.search)),
                                            q_objective="spread", movegen="quackle"))
    _STATE.update(model=NetworkEvaluator(model_from_checkpoint(ck, "best_model")).eval(),
                  words=words, base=base, simulator=Simulator(words, movegen=base.movegen),
                  magpie=MagpieEngine(seconds=magpie_seconds, seed=os.getpid()))


def parse_sim(out: str):
    """MAGPIE ``gs`` table -> [(Move, score, win %, equity)] in MAGPIE's order."""
    from rackzero.magpie import parse_line
    rows = []
    for line in out.splitlines():
        if not re.match(r"^\s*\d+:\s", line):
            continue
        tokens = line.split()
        try:
            dash = tokens.index("-")
            rows.append((parse_line(line), int(tokens[dash - 1]), float(tokens[dash + 1]),
                         float(tokens[dash + 3])))
        except (ValueError, IndexError):
            continue
    return rows


def _position(task):
    from rackzero.features import belief_from_mean, encode_record
    from rackzero.game import Game
    from rackzero.macondo import position_cgp
    from rackzero.magpie import LEXICON
    from rackzero.quackle import move_key
    from rackzero.search import Search
    seed, max_ply, min_bag, max_bag = task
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
        r = driver.run(info, moves=legal, belief=game.belief)
        moves = list(r.moves)
        corvid = int(r.selected)
        board = obs["board"]
        mp = st["magpie"]
        mp._start()
        cgp = position_cgp(obs, mp.rng, lexicon=LEXICON).replace("lex ", "-lex ")
        mp._run("cgp " + cgp.rstrip(";"))
        t = time.perf_counter()
        sim = parse_sim(mp._run("gs -"))
        magpie_seconds = time.perf_counter() - t
        if len(sim) < 2:
            return None
        by_key = {move_key(board, m): (score, win, eq) for m, score, win, eq in sim}
        best_key = move_key(board, sim[0][0])
        keys = [move_key(board, m.move) for m in moves]
        mean = driver._belief_input(info, game.belief)
        _, q0 = st["model"].predict_q(info, tuple(moves), mean)
        inserted = False
        if best_key not in keys:
            legal_keys = {move_key(board, m.move): m for m in legal}
            if best_key not in legal_keys:
                return None
            unsimmed = [i for i, k in enumerate(keys) if k not in by_key and i != corvid]
            slot = (min(unsimmed, key=lambda i: q0[i]) if unsimmed else
                    min((i for i in range(len(moves)) if i != corvid), key=lambda i: q0[i]))
            moves[slot] = legal_keys[best_key]
            keys[slot] = best_key
            inserted = True
            _, q0 = st["model"].predict_q(info, tuple(moves), mean)
        K = st["base"].candidates
        record = encode_record(info, tuple(moves), belief_from_mean(info, mean), K)
        mask = np.zeros(K, dtype=np.bool_)
        eq = np.zeros(K, dtype=np.float32)
        win = np.zeros(K, dtype=np.float32)
        for i, k in enumerate(keys):
            if k in by_key:
                mask[i] = True
                eq[i], win[i] = by_key[k][2], by_key[k][1]
        q = np.zeros(K, dtype=np.float32)
        q[:len(moves)] = q0
        record.update(q0=q, teach_mask=mask, teach_eq=eq, teach_win=win,
                      magpie_best=np.int16(keys.index(best_key)), corvid=np.int16(corvid),
                      inserted=np.bool_(inserted), bag=np.int16(bag))
        corvid_sim = by_key.get(keys[corvid])
        best = by_key[best_key]
        diag = {"seed": int(seed), "bag": bag, "inserted": inserted,
                "same": keys[corvid] == best_key, "simmed": int(mask.sum()),
                "corvid_rank": next((i for i, (m, *_r) in enumerate(sim)
                                     if move_key(board, m) == keys[corvid]), None),
                "corvid_win": None if corvid_sim is None else corvid_sim[1],
                "corvid_eq": None if corvid_sim is None else corvid_sim[2],
                "best_win": best[1], "best_eq": best[2], "magpie_seconds": magpie_seconds}
        return record, diag
    finally:
        game.close()


def generate(a):
    from rackzero.features import stack_records
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(a.seed + 7919 * i, a.max_ply, a.min_bag, a.max_bag)
             for i in range(int(a.positions * 2) + 8)]
    pool = get_context("spawn").Pool(a.workers, _init, (a.checkpoint, a.magpie_seconds))
    records, started, part = [], time.time(), 0
    diag_handle = (out / "diag.jsonl").open("a", encoding="utf-8")

    def flush():
        nonlocal records, part
        if records:
            np.savez_compressed(out / f"part{a.seed}_{part:03d}.npz", **stack_records(records))
            part += 1
            records = []

    done = 0
    for result in pool.imap_unordered(_position, tasks):
        if result is None:
            continue
        record, diag = result
        records.append(record)
        diag_handle.write(json.dumps(diag) + "\n"); diag_handle.flush()
        done += 1
        if len(records) >= 1000:
            flush()
        if done % 100 == 0:
            print(f"{done} positions ({time.time() - started:.0f}s)", flush=True)
        if done >= a.positions:
            break
    flush()
    diag_handle.close()
    print(f"done: {done} positions in {time.time() - started:.0f}s", flush=True)
    sys.stdout.flush()
    for worker in pool._pool:
        worker.kill()
    os._exit(0)


def load(paths):
    files = []
    for p in paths:
        p = Path(p)
        files += sorted(p.glob("part*.npz")) if p.is_dir() else [p]
    parts = []
    for f in files:
        with np.load(f) as z:
            parts.append({k: z[k] for k in z.files})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def targets(data):
    """Per-position Q targets: simulated moves keep the original mean Q and take MAGPIE's
    equity differences / 100; others keep their original Q."""
    mask, eq, q0 = data["teach_mask"], data["teach_eq"].astype(np.float64), data["q0"]
    n = mask.sum(1, keepdims=True).clip(min=1)
    eq_mean = (eq * mask).sum(1, keepdims=True) / n
    q_mean = (q0 * mask).sum(1, keepdims=True) / n
    return np.where(mask, q_mean + (eq - eq_mean) / 100, q0).astype(np.float32)


def train(a):
    import copy
    import torch
    torch.set_num_threads(a.threads)
    from rackzero.checkpoints import atomic_checkpoint, load_checkpoint, model_from_checkpoint
    from rackzero.features import to_tensors
    device = a.device
    ck = load_checkpoint(a.checkpoint)
    model = model_from_checkpoint(ck, "best_model").to(device)
    frozen = copy.deepcopy(model).eval()
    data = load(a.data)
    data["q_teach"] = targets(data)
    n = len(data["q0"])
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(n)
    val, tr = order[:int(n * a.validation)], order[int(n * a.validation):]
    extra = ("q0", "teach_mask", "teach_eq", "teach_win", "magpie_best", "corvid", "inserted",
             "bag", "q_teach")
    model_fields = [k for k in data if k not in extra]

    def batch(index):
        b = to_tensors({k: data[k][index] for k in model_fields}, device)
        t = {k: torch.from_numpy(np.ascontiguousarray(data[k][index])).to(device)
             for k in ("q_teach", "teach_mask", "magpie_best")}
        return b, t

    def losses(out, ref, b, t):
        mask = b["cand_mask"]
        teach = t["teach_mask"]
        w = torch.where(teach, torch.ones_like(out["q"]), a.anchor * torch.ones_like(out["q"]))
        w = w * mask
        q_loss = (w * (out["q"] - t["q_teach"]).square()).sum() / w.sum()
        # Q in points / 100: scale up so a 1-point error matters like the TD loss does.
        keep = ((out["value"] - ref["value"]).square().mean()
                + (out["margin"] - ref["margin"]).square().mean())
        if "qwin" in out:
            keep = keep + ((out["qwin"] - ref["qwin"]).square() * mask).sum() / mask.sum()
        return q_loss, keep

    @torch.no_grad()
    def evaluate(net, index=None):
        net.eval()
        index = val if index is None else index
        agree = agree0 = 0
        gap = []
        for s in range(0, len(index), 512):
            idx = index[s:s + 512]
            b, t = batch(idx)
            q = net(b)["q"].masked_fill(~b["cand_mask"], -1e9)
            pick = q.argmax(1).cpu().numpy()
            best = t["magpie_best"].cpu().numpy()
            agree += int((pick == best).sum())
            eq = data["teach_eq"][idx]
            m = data["teach_mask"][idx]
            for j in range(len(idx)):
                if m[j, pick[j]]:
                    gap.append(eq[j, best[j]] - eq[j, pick[j]])
        return {"agree_magpie": agree / len(index), "eq_gap_simmed": float(np.mean(gap)),
                "simmed_picks": len(gap) / len(index)}

    print(f"{n} positions ({len(tr)} train / {len(val)} validation); "
          f"MAGPIE best inserted {data['inserted'].mean():.3f}; "
          f"corvid == MAGPIE {np.mean(data['corvid'] == data['magpie_best']):.3f}", flush=True)
    print("before:", evaluate(model), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * math.ceil(len(tr) / a.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    history = []
    for epoch in range(1, a.epochs + 1):
        model.eval()   # batch-norm statistics stay fixed (dropout is 0): only weights move
        perm = rng.permutation(tr)
        tot_q = tot_k = 0.0
        for s in range(0, len(perm), a.batch_size):
            b, t = batch(perm[s:s + a.batch_size])
            out = model(b)
            with torch.no_grad():
                ref = frozen(b)
            q_loss, keep = losses(out, ref, b, t)
            loss = 1e4 * q_loss / 100 + a.keep * keep
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot_q += float(q_loss); tot_k += float(keep)
        nb = math.ceil(len(perm) / a.batch_size)
        ev = evaluate(model)
        ev["train_agree"] = evaluate(model, tr[:3000])["agree_magpie"]
        ev.update(epoch=epoch, q_rmse_pts=100 * math.sqrt(tot_q / nb), keep=tot_k / nb)
        history.append(ev)
        print(ev, flush=True)
    model = model.cpu().eval()
    payload = dict(ck)
    state = model.state_dict()
    payload["best_model"] = state
    payload["model"] = state
    payload["replay"] = None
    hist = list(ck.get("history") or [])
    hist.append({"magpie_teacher": {"data": [str(p) for p in a.data], "positions": n,
                                    "epochs": a.epochs, "lr": a.lr, "anchor": a.anchor,
                                    "keep": a.keep, "history": history}})
    payload["history"] = hist
    atomic_checkpoint(a.output, payload)
    print(f"wrote {a.output}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--checkpoint", required=True)
    g.add_argument("--positions", type=int, default=20000)
    g.add_argument("--magpie-seconds", type=float, default=5.0)
    g.add_argument("--min-bag", type=int, default=5)
    g.add_argument("--max-bag", type=int, default=100)
    g.add_argument("--max-ply", type=int, default=40)
    g.add_argument("--seed", type=int, default=700000)
    g.add_argument("--workers", type=int, default=16)
    g.add_argument("--output", required=True)
    t = sub.add_parser("train")
    t.add_argument("--checkpoint", required=True)
    t.add_argument("--data", nargs="+", required=True)
    t.add_argument("--output", required=True)
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--anchor", type=float, default=0.2, help="weight of unsimulated candidates")
    t.add_argument("--keep", type=float, default=1.0, help="weight keeping other heads fixed")
    t.add_argument("--validation", type=float, default=0.1)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--threads", type=int, default=8)
    t.add_argument("--device", default="cpu")
    a = p.parse_args()
    generate(a) if a.cmd == "generate" else train(a)


if __name__ == "__main__":
    main()

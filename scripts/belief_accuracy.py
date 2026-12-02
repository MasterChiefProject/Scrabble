"""How much does an opponent model sharpen Corvid's guess of the opponent's rack?

Corvid (iteration 50, network moves) plays itself; at every turn we compare the mover's
belief (expected count of each tile on the opponent's rack) with the opponent's true
rack. Arms: uniform (Corvid's training setting), the "keeps good tiles" leave likelihood
at several beta, and a score-softmax policy likelihood. Skill = 1 - error / error(uniform).

  python scripts/belief_accuracy.py --games 200 --workers 8 --output results/signal/belief.json
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
CK = ROOT / "runs/tdxwin-20261127-170251/checkpoints/iteration_0050.pt"
_S = {}
PARTICLES = 32


def _setup():
    import torch
    torch.set_num_threads(1)
    from rackzero.checkpoints import checkpoint_config, load_checkpoint, model_from_checkpoint
    from rackzero.game import Simulator
    from rackzero.models.networks import NetworkEvaluator
    from rackzero.search import SearchConfig
    from rackzero.training import lexicon_for
    ck = load_checkpoint(CK)
    cfg = checkpoint_config(ck)
    _S["net"] = NetworkEvaluator(model_from_checkpoint(ck, "best_model")).eval()
    _S["words"] = lexicon_for(cfg).words
    _S["sim"] = Simulator(_S["words"], movegen="fast")
    _S["cfg"] = replace(SearchConfig(**asdict(cfg.search)), root_noise_fraction=0.0)


def likelihood(arm):
    from rackzero.belief import LeaveLikelihood, SoftmaxScorePolicy
    if arm == "uniform":
        return None
    if arm.startswith("leave"):
        return LeaveLikelihood(float(arm.split()[1]))
    return SoftmaxScorePolicy(_S["sim"], float(arm.split()[1]))


def _play(job):
    arm, seed = job
    from rackzero.game import Game
    from rackzero.search import Search
    rng = np.random.default_rng(seed)
    game = Game(_S["words"], particles=PARTICLES, movegen="fast", belief_likelihood=likelihood(arm))
    out = []
    try:
        info = game.reset(seed=seed, rng=np.random.default_rng(seed + 1))
        search = Search(_S["sim"], _S["net"], _S["cfg"], rng)
        for ply in range(200):
            obs = info.observation
            p = int(obs["player"])
            if ply >= 2 and int(obs["bag_size"]) > 0:
                true = np.asarray(game._information_for(1 - p).observation["rack"], dtype=float)
                exp = np.asarray(game.belief.expected(), dtype=float)
                unseen = np.asarray(obs["rack"]) * 0  # placeholder for clarity
                out.append({"err": float(((exp - true) ** 2).sum()),
                            "blank_p": float(min(exp[26], 1.0)), "blank": float(true[26] > 0),
                            "s_p": float(min(exp[18], 1.0)), "s": float(true[18] > 0),
                            "bag": int(obs["bag_size"])})
            r = search.run(info, moves=game.legal_moves(), belief=game.belief)
            info, term, trunc = game.step(r.moves[int(r.selected)].move)
            if term or trunc:
                break
    finally:
        game.close()
    return arm, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--arms", nargs="+", default=["uniform", "leave 0.05", "leave 0.1", "leave 0.2", "softmax 10"])
    ap.add_argument("--particles", type=int, default=32)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    global PARTICLES
    PARTICLES = a.particles
    jobs = [(arm, 50000 + i) for i in range(a.games) for arm in a.arms]
    rows = {arm: [] for arm in a.arms}
    with mp.get_context("fork").Pool(a.workers, _setup) as pool:
        for arm, out in pool.imap_unordered(_play, jobs):
            rows[arm].extend(out)
    res = {}
    base = np.mean([r["err"] for r in rows["uniform"]])
    for arm, rs in rows.items():
        err = np.array([r["err"] for r in rs])
        bl = np.mean([(r["blank_p"] - r["blank"]) ** 2 for r in rs])
        sb = np.mean([(r["s_p"] - r["s"]) ** 2 for r in rs])
        res[arm] = {"positions": len(rs), "sq_error": float(err.mean()),
                    "sq_error_se": float(err.std() / np.sqrt(len(err))),
                    "skill_vs_uniform": float(1 - err.mean() / base),
                    "blank_brier": float(bl), "s_brier": float(sb)}
        print(arm, res[arm], flush=True)
    Path(a.output).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

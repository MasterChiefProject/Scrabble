"""Partial correlations for the exchange probe: Corvid Q vs MAGPIE leave, within position,
controlling for leave size (one-hot) and/or the hand leave formula."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import explain_leaves as el

def resid(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta

def main(out):
    table = el.load_leaves("results/explain/NWLWOW24_magpie_leaves.csv")
    pos = el.positions(f"{el.RUN}/iteration_0050.pt", 300, 20, 123000, 16)
    items, keeps_all = [], []
    for s, info, rack in pos:
        keeps, moves = el.exchange_moves(rack)
        items.append((info, moves)); keeps_all.append(keeps)
    arms = [("random init", f"{el.RUN}/iteration_0100.pt", True)] + \
           [(f"iteration {c}", f"{el.RUN}/iteration_{c:04d}.pt", False) for c in (5, 25, 50, 100)]
    res = {}
    qsets = {}
    for name, path, rnd in arms:
        net, _ = el.evaluator(path, random_init=rnd)
        qs = []
        for i in range(0, len(items), 32):
            qs += [np.asarray(q) * 100 for _, q in net.predict_q_many(items[i:i + 32])]
        qsets[name] = qs
    hand = None
    for name in ["hand formula"] + list(qsets):
        r = {}
        for ctrl in ("none", "size", "size+formula"):
            X_all, Y_all = [], []
            for j, keeps in enumerate(keeps_all):
                m = np.array([table[k] for k in keeps])
                f = np.array([el.formula(k) for k in keeps])
                x = f if name == "hand formula" else qsets[name][j]
                cols = [np.ones(len(keeps))]
                if ctrl != "none":
                    sizes = np.array([len(k) for k in keeps])
                    cols += [(sizes == s).astype(float) for s in range(1, 7)]
                if ctrl == "size+formula" and name != "hand formula":
                    cols.append(f)
                C = np.stack(cols, 1)
                X_all.append(resid(x, C)); Y_all.append(resid(m, C))
            x = np.concatenate(X_all); y = np.concatenate(Y_all)
            r[ctrl] = round(float(np.corrcoef(x, y)[0, 1]), 3) if x.std() > 1e-9 else None
        res[name] = r
        print(name, r, flush=True)
    Path(out).write_text(json.dumps(res, indent=1))

if __name__ == "__main__":
    main(sys.argv[1])

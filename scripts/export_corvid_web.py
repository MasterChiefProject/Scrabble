"""Export a Corvid checkpoint for the browser demo (docs/corvid.js) and parity test cases.

Writes docs/models/<name>.bin (little-endian float32 weights, batch norm folded into the
convolutions) and docs/models/<name>.json (layer table, config, provenance).

With --cases PATH, also plays --plies plies of Corvid self-play (moves by Q, uniform
opponent-rack belief, the same inputs the browser uses) and saves, per position, the
observation, every legal move, the 32-move shortlist, the network record and the
network's outputs, so tests/web/corvid.test.js can check the JavaScript port.

  python scripts/export_corvid_web.py \
      --checkpoint runs/tdxwin-20261127-170251/checkpoints/iteration_0050.pt \
      --name corvid-it50 [--cases /tmp/corvid_cases.json --plies 60]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))


def fold(conv_w, conv_b, bn):
    """Conv(+bias) followed by eval-mode BatchNorm2d -> one conv's (weight, bias)."""
    scale = bn.weight.detach() / (bn.running_var + bn.eps).sqrt()
    shift = bn.bias.detach() - bn.running_mean * scale
    w = conv_w.detach() * scale[:, None, None, None]
    b = shift + (conv_b.detach() * scale if conv_b is not None else 0)
    return w, b


def export(model, path_bin: Path, path_json: Path, meta: dict):
    import torch
    from torch import nn

    c = model.config
    if c.arch != "resnet" or c.norm != "batch" or c.policy_attention_layers or c.after_head:
        raise SystemExit("Only resnet + batch norm, no attention/afterstate head, is supported")
    tensors: list[tuple[str, torch.Tensor]] = []

    def add(name, t):
        tensors.append((name, t.detach().float().contiguous()))

    def mlp(prefix, seq):
        linears = [m for m in seq if isinstance(m, nn.Linear)]
        for i, lin in enumerate(linears):
            add(f"{prefix}.{i}.w", lin.weight)
            add(f"{prefix}.{i}.b", lin.bias)

    mlp("rack", model.rack_encoder)
    mlp("belief", model.belief_encoder)
    mlp("global", model.global_encoder)
    # Stem: BN(conv(p) + ctx_linear(ctx)) -> fold the BN scale into both terms.
    bn = model.stem_norm
    scale = bn.weight.detach() / (bn.running_var + bn.eps).sqrt()
    shift = bn.bias.detach() - bn.running_mean * scale
    add("stem.w", model.stem.weight.detach() * scale[:, None, None, None])
    add("stem_ctx.w", model.stem_context.weight.detach() * scale[:, None])
    add("stem_ctx.b", model.stem_context.bias.detach() * scale + shift)
    for i, block in enumerate(model.blocks):
        w, b = fold(block.conv1.weight, block.conv1.bias, block.norm1)
        add(f"block{i}.conv1.w", w); add(f"block{i}.conv1.b", b)
        w, b = fold(block.conv2.weight, block.conv2.bias, block.norm2)
        add(f"block{i}.conv2.w", w); add(f"block{i}.conv2.b", b)
    mlp("latent", model.latent)
    add("spatial.w", model.spatial.weight); add("spatial.b", model.spatial.bias)
    mlp("move", model.move_encoder)
    add("latent_to_move.w", model.latent_to_move.weight)
    add("latent_to_move.b", model.latent_to_move.bias)
    mlp("q", model.q)
    if model.qwin is not None:
        mlp("qwin", model.qwin)
    mlp("value_trunk", model.value_trunk)
    add("value.w", model.value.weight); add("value.b", model.value.bias)
    add("margin.w", model.margin.weight); add("margin.b", model.margin.bias)
    add("premiums", model.premiums[0])

    table, offset, chunks = [], 0, []
    for name, t in tensors:
        arr = t.cpu().numpy().astype("<f4")
        table.append({"name": name, "shape": list(arr.shape), "offset": offset})
        offset += arr.size
        chunks.append(arr.ravel())
    blob = np.concatenate(chunks).astype("<f4").tobytes()
    path_bin.parent.mkdir(parents=True, exist_ok=True)
    path_bin.write_bytes(blob)
    manifest = {"format": "corvid-web-1", "weights": path_bin.name,
                "sha256": hashlib.sha256(blob).hexdigest(),
                "config": {k: getattr(c, k) for k in ("channels", "blocks", "latent", "rack_dim",
                                                      "belief_dim", "global_dim", "move_dim",
                                                      "policy_hidden", "value_hidden")},
                "tensors": table, **meta}
    path_json.write_text(json.dumps(manifest, indent=1))
    print(f"wrote {path_bin} ({len(blob) / 1e6:.2f} MB) and {path_json}")


def move_json(m):
    mv = m.move
    return {"kind": mv.kind, "row": int(mv.row), "col": int(mv.col), "dir": int(mv.direction),
            "word": mv.word, "blanks": [int(b) for b in mv.blanks], "exchange": mv.exchange,
            "score": int(m.score)}


def cases(model, cfg, args):
    import torch
    from rackzero.features import belief_summary, encode_record, public_scalars, unseen_counts
    from rackzero.game import Game
    from rackzero.search import shortlist
    from rackzero.training import lexicon_for
    from rackzero.features import stack_records, to_tensors

    words = lexicon_for(cfg).words
    game = Game(words, particles=4, rng=np.random.default_rng(args.seed), movegen="fast")
    game.reset(seed=args.seed)
    out = []
    for ply in range(args.plies):
        info = game.information()
        obs = info.observation
        legal = game.legal_moves()
        short = shortlist(tuple(legal), 32, obs, "mixed")
        belief = belief_summary(info, None)
        record = encode_record(info, short, belief, len(short))
        with torch.inference_mode():
            o = model(to_tensors(stack_records([record]), None), policy=True)
        q = o["q"][0].numpy()
        out.append({
            "board": np.asarray(obs["board"]).reshape(-1).tolist(),
            "blanks": np.asarray(obs["board_blanks"]).reshape(-1).tolist(),
            "rack": np.asarray(obs["rack"]).tolist(),
            "scalars": public_scalars(info).tolist(),
            "unseen": unseen_counts(info).tolist(),
            "legal": [move_json(m) for m in legal],
            "shortlist": [move_json(m) for m in short],
            "record": {k: np.asarray(v).tolist() for k, v in record.items()},
            "out": {k: o[k][0].numpy().tolist() for k in ("q", "qwin", "logits")} |
                   {"value": float(o["value"][0]), "margin": float(o["margin"][0])},
        })
        best = short[int(np.argmax(q))]
        _, terminal, truncated = game.step(best.move)
        if terminal or truncated:
            break
    game.close()
    Path(args.cases).write_text(json.dumps(out))
    print(f"wrote {len(out)} cases to {args.cases}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--cases")
    p.add_argument("--plies", type=int, default=60)
    p.add_argument("--seed", type=int, default=12345)
    args = p.parse_args()

    import torch
    torch.set_num_threads(4)
    from rackzero.checkpoints import checkpoint_config, load_checkpoint, model_from_checkpoint
    ck = load_checkpoint(args.checkpoint)
    cfg = checkpoint_config(ck)
    model = model_from_checkpoint(ck, "best_model").eval()
    meta = {"checkpoint": args.checkpoint, "iteration": int(ck.get("iteration", -1)),
            "parameters": int(sum(p.numel() for p in model.parameters()))}
    export(model, ROOT / "docs/models" / f"{args.name}.bin", ROOT / "docs/models" / f"{args.name}.json", meta)
    if args.cases:
        cases(model, cfg, args)


if __name__ == "__main__":
    main()

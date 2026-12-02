"""Play out a style-comparison position where our agent and championship Quackle disagree.

The position is rebuilt exactly as style_compare.py built it (agent self-play from the
row's seed with --pos-checkpoint). From there --play-checkpoint plays our side (Q root
selection, as in evaluation) and Quackle's championship player (Smart Bogowin,
--quackle-seconds per turn) plays the other side to the end of the game.

Writes a replay record (every ply: mover, move, score, both racks, board, scores, bag)
with both players' ranked candidates at the key position, for docs/replay.html.

  python scripts/example_game.py --seed 7494265 --output docs/examples/kava.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

RUN = "runs/tdxwin-20261127-170251/checkpoints"


def load(path):
    import torch
    torch.set_num_threads(1)
    from rackzero.checkpoints import checkpoint_config, load_checkpoint, model_from_checkpoint
    from rackzero.models.networks import NetworkEvaluator
    from rackzero.search import SearchConfig
    ck = load_checkpoint(path)
    cfg = checkpoint_config(ck)
    search = replace(SearchConfig(**asdict(cfg.search)), root_selection="q",
                     q_prior_weight=1.0, root_noise_fraction=0.0)
    return NetworkEvaluator(model_from_checkpoint(ck, "best_model")).eval(), cfg, search


def describe(obs, move, score=None):
    if move.kind == "exchange":
        return f"exchange {move.exchange}"
    if move.kind == "pass":
        return "pass"
    from scrabble_gym.environment import DIRECTIONS
    dr, dc = DIRECTIONS[move.direction]
    word = "".join(ch.lower() if i in move.blanks else ch for i, ch in enumerate(move.word))
    # Mark letters already on the board with parentheses, as in Quackle notation.
    out = []
    for i, ch in enumerate(word):
        r, c = move.row + dr * i, move.col + dc * i
        out.append(f"({ch})" if obs["board"][r, c] else ch)
    coord = (f"{move.row + 1}{'ABCDEFGHIJKLMNO'[move.col]}" if move.direction == 0
             else f"{'ABCDEFGHIJKLMNO'[move.col]}{move.row + 1}")
    text = f"{coord} {''.join(out).replace(')(', '')}"
    return text + (f" {score}" if score is not None else "")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--pos-checkpoint", default=f"{RUN}/iteration_0045.pt")
    p.add_argument("--play-checkpoint", default=f"{RUN}/iteration_0050.pt")
    p.add_argument("--max-ply", type=int, default=28)
    p.add_argument("--quackle-seconds", type=int, default=20)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    from rackzero.game import Game, Simulator, letters, used_tiles
    from rackzero.quackle import QuackleEngine
    from rackzero.search import Search
    from rackzero.training import lexicon_for

    pos_model, cfg, pos_search = load(args.pos_checkpoint)
    play_model, _, play_search = load(args.play_checkpoint)
    words = lexicon_for(cfg).words
    simulator = Simulator(words)
    quackle = QuackleEngine(words, sim_seconds=args.quackle_seconds)

    seed = args.seed
    rng = np.random.default_rng(seed)
    game = Game(words, particles=pos_search.particles, rng=np.random.default_rng(seed + 1), movegen="fast")
    info = game.reset(seed=int(seed % 2**31))
    search = Search(simulator, pos_model, pos_search, rng)

    plies = []

    def snapshot():
        obs = game.information().observation
        racks = [letters(game._information_for(q).observation["rack"]) for q in (0, 1)]
        board = ["".join("." if not obs["board"][r, c] else
                         ("abcdefghijklmnopqrstuvwxyz"[obs["board"][r, c] - 1] if obs["board_blanks"][r, c]
                          else "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[obs["board"][r, c] - 1]) for c in range(15))
                 for r in range(15)]
        return {"board": board, "racks": racks, "scores": [int(s) for s in game.scores],
                "bag": int(obs["bag_size"]), "to_move": int(obs["player"])}

    def play(move, score, who):
        obs = game.information().observation
        before = snapshot()
        used = used_tiles(obs, move) if move.kind == "place" else np.zeros(27, dtype=np.int64)
        leave = np.asarray(obs["rack"]) - (used if move.kind == "place" else 0)
        nonlocal_info = game.step(move)
        plies.append({"player": int(obs["player"]), "who": who, "move": describe(obs, move, score),
                      "kind": move.kind, "score": int(score), "rack": before["racks"][int(obs["player"])],
                      "leave": letters(leave) if move.kind == "place" else "",
                      "after": snapshot()})
        return nonlocal_info

    start = snapshot()
    for _ in range(int(rng.integers(0, args.max_ply + 1))):
        legal = game.legal_moves()
        result = search.run(game.information(), moves=legal, belief=game.belief)
        m = result.moves[int(result.selected)]
        info, terminal, truncated = play(m.move, m.score, "setup (self-play)")
        if terminal or truncated:
            sys.exit("game ended before the position")

    key_ply = len(plies)
    obs = game.information().observation
    legal = game.legal_moves()
    root = int(obs["player"])
    key = {"ply": key_ply, "rack": letters(np.asarray(obs["rack"])), "bag": int(obs["bag_size"]),
           "scores": [int(s) for s in game.scores], "player": root}

    pos_res = search.run(game.information(), moves=legal, belief=game.belief)
    key["pos_checkpoint_move"] = describe(obs, pos_res.moves[int(pos_res.selected)].move,
                                          pos_res.moves[int(pos_res.selected)].score)
    play_rng = np.random.default_rng(seed + 2)
    ours_search = Search(simulator, play_model, play_search, play_rng)
    res = ours_search.run(game.information(), moves=legal, belief=game.belief)
    order = np.argsort(-np.asarray(res.q))[:6]
    key["ours"] = [{"move": describe(obs, res.moves[i].move, res.moves[i].score),
                    "q": round(100 * float(res.q[i]), 1),
                    "win": None if res.win is None else round(float(res.win[i]), 3)} for i in order]
    ranked = quackle.rank_legal(obs, legal)
    key["quackle"] = [{"move": describe(obs, legal[i].move, legal[i].score), "equity": round(float(e), 1)}
                      for i, e in ranked[:6]]
    print("position", key, flush=True)

    m = res.moves[int(res.selected)]
    info, terminal, truncated = play(m.move, m.score, "ours")
    while not (terminal or truncated):
        obs = game.information().observation
        legal = game.legal_moves()
        if int(obs["player"]) == root:
            r = ours_search.run(game.information(), moves=legal, belief=game.belief)
            m = r.moves[int(r.selected)]
            who = "ours"
        else:
            m = legal[quackle.choose(obs, legal)]
            who = "quackle"
        info, terminal, truncated = play(m.move, m.score, who)
        print(plies[-1]["who"], plies[-1]["move"], plies[-1]["after"]["scores"], flush=True)

    final = [int(s) for s in game.scores]
    record = {"seed": seed, "pos_checkpoint": args.pos_checkpoint, "play_checkpoint": args.play_checkpoint,
              "quackle_seconds": args.quackle_seconds, "ours": root, "start": start, "plies": plies,
              "key": key, "final": final, "ours_won": final[root] > final[1 - root],
              "truncated": bool(truncated)}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(record, indent=1))
    print("final", final, "ours", root, "won" if record["ours_won"] else "lost")
    game.close()
    quackle.close()


if __name__ == "__main__":
    main()

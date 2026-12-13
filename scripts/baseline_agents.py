"""Repo baseline agents for Python matches: Python port of docs/agents.js createDPAgent, plus the repo DQN.

V(s,d) = max_a [score(s,a) + 0.9 V(next(s,a), d-1)] over the beamWidth highest-scoring
placements, own rack only (no draws, no opponent moves); depth 3, beam 6. With no
placement it falls back to the greedy baseline's exchange/pass choice.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import numpy as np
import rackzero.evaluation as ev
import rackzero.game as game_mod
from rackzero.agents import choose as base_choose
from rackzero.game import used_tiles, premium_multipliers
from rackzero.game.movegen import generate, BoardCache
from scrabble_gym.environment import ALPHABET, DIRECTIONS

DEPTH, BEAM, GAMMA = 3, 6, 0.9
_current = {}

_orig_legal = game_mod.Game.legal_moves
def _legal(self):
    _current["game"] = self
    return _orig_legal(self)
game_mod.Game.legal_moves = _legal


def _tools():
    g = _current["game"]
    if "cache" not in _current:
        _current["cache"] = BoardCache(g._env.words, *premium_multipliers())
    return g._env._trie, _current["cache"]


def _place(board, blanks, move):
    board, blanks = board.copy(), blanks.copy()
    dr, dc = DIRECTIONS[move.direction]
    for i, letter in enumerate(move.word):
        r, c = move.row + dr * i, move.col + dc * i
        if not board[r, c]:
            board[r, c] = ALPHABET.index(letter.upper()) + 1
            blanks[r, c] = i in move.blanks
    return board, blanks


def _top(moves):
    places = [m for m in moves if m.move.kind == "place"]
    return sorted(places, key=lambda m: -m.score)[:BEAM]


def dp_choose(info, moves):
    trie, cache = _tools()
    obs = info.observation
    memo = {}

    def value(board, blanks, rack, remaining):
        if remaining <= 0 or rack.sum() == 0:
            return 0.0
        key = (remaining, board.tobytes(), blanks.tobytes(), rack.tobytes())
        if key in memo:
            return memo[key]
        best = 0.0
        for cand in _top(generate(board, blanks, rack, 0, trie, cache)):
            nb, nbl = _place(board, blanks, cand.move)
            used = used_tiles({"board": board, "board_blanks": blanks, "rack": rack}, cand.move)
            best = max(best, cand.score + GAMMA * value(nb, nbl, rack - used, remaining - 1))
        memo[key] = best
        return best

    top = _top(moves)
    if not top:
        return None
    best, best_value = top[0].move, -np.inf
    for cand in top:
        nb, nbl = _place(obs["board"], obs["board_blanks"], cand.move)
        rest = np.asarray(obs["rack"]) - used_tiles(obs, cand.move)
        v = cand.score + GAMMA * value(nb, nbl, rest, DEPTH - 1)
        if v > best_value:
            best, best_value = cand.move, v
    return best


def _dqn():
    """Repo DoubleDQN from $DQN_CHECKPOINT; dictionary hash from $DQN_WORDS (default WOW24)."""
    if "dqn" not in _current:
        import os
        from pathlib import Path
        module = _current.setdefault("dqn_module", _dqn_module())
        DoubleDQN = module.DoubleDQN
        from scrabble_gym.dqn import dictionary_hash
        words = Path(os.environ.get("DQN_WORDS", str(Path(__file__).resolve().parents[1] / "WOW24v3.zip")))
        path = Path(os.environ["DQN_CHECKPOINT"])
        expected = dictionary_hash(words)
        if os.environ.get("DQN_ALLOW_LEXICON_MISMATCH"):
            # Play a checkpoint trained on another word list (e.g. docs/words.txt) in this
            # lexicon's games: it only ranks the legal moves it is given.
            import torch
            expected = torch.load(path, map_location="cpu", weights_only=True)["dictionary_sha256"]
        _current["dqn"] = DoubleDQN.load(path, expected)
    return _current["dqn"]


def _dqn_module():
    """Current DQN code (schema 3), or the original schema-1 code for older checkpoints."""
    import os, torch
    from pathlib import Path
    schema = torch.load(Path(os.environ["DQN_CHECKPOINT"]), map_location="cpu", weights_only=True)["schema"]
    if schema == 1:
        import dqn_schema1 as module
    else:
        import scrabble_gym.dqn as module
    return module


def dqn_choose(info, moves):
    module = _current.setdefault("dqn_module", _dqn_module())
    Candidates, encode_state = module.Candidates, module.encode_state
    obs = info.observation
    return moves[_dqn().choose(encode_state(obs), Candidates.from_moves(obs, moves))].move



def choose(kind, info, moves, rng, model=None):
    if kind == "dqn":
        return dqn_choose(info, moves)
    if kind == "dp":
        move = dp_choose(info, moves)
        return move if move is not None else base_choose("greedy", info, moves, rng, model)
    return base_choose(kind, info, moves, rng, model)

"""Corvid's own simulation (the bridge's CSIM request).

Quackle supplies the rules only (placements, scores, board updates; its evaluator is
switched to score-only in these processes). Every move choice and value comes from a
leave table read out of Corvid's network (scripts/corvid_leaves.py), scaled by
``scale``: candidates are the best moves by score + leave; each is played out on
shared sampled worlds (opponent rack uniform from the unseen tiles, then the bag
order) for ``plies`` replies chosen the same way; the move with the best mean
spread change plus final leaves is picked.
"""

from __future__ import annotations

import os
import subprocess

import numpy as np

from rackzero.features import unseen_counts
from rackzero.game import InformationState
from rackzero.quackle import _across_if_single, _root, _target, lexicon_dawg, move_key
from scrabble_gym.environment import ALPHABET, Move, ScoredMove


def _cells(board, blanks) -> str:
    return "".join("." if not board[r, c] else
                   (ALPHABET[int(board[r, c]) - 1].lower() if blanks[r, c]
                    else ALPHABET[int(board[r, c]) - 1])
                   for r in range(15) for c in range(15))


def _letters(counts) -> str:
    return "".join(letter * int(n) for letter, n in zip(ALPHABET, counts))


class CorvidSim:
    def __init__(self, words: frozenset[str], leaves: str, scale: float = 1.5,
                 candidates: int = 12, plies: int = 2, iterations: int = 200,
                 executable: str | None = None, seed: int = 0):
        self.root = _root()
        self.executable = executable or os.environ.get(
            "RACKZERO_CSIM_BRIDGE", str(_target() / "build" / "quackle_bridge"))
        self.dawg = lexicon_dawg(words)
        self.leaves, self.scale = str(leaves), float(scale)
        self.candidates, self.plies, self.iterations = candidates, plies, iterations
        self.rng = np.random.default_rng(seed)
        self._process = None

    def _start(self):
        if self._process is None or self._process.poll() is not None:
            self._process = subprocess.Popen(
                [self.executable, str(self.dawg.relative_to(self.root)), "--serve",
                 "--leaves", self.leaves, "--leave-scale", str(self.scale)],
                cwd=self.root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1)
        return self._process

    def simulate(self, observation: dict, unseen, candidates=None, plies=None, iterations=None,
                 seed=None) -> list[dict]:
        """Candidates with their static equity and simulated mean (points, mover's view)."""
        board = np.asarray(observation["board"]).reshape(15, 15)
        blanks = np.asarray(observation["board_blanks"]).reshape(15, 15)
        rack = _letters(observation["rack"])
        unseen_text = _letters(unseen) or "-"
        seed = int(self.rng.integers(0, 2**62)) if seed is None else int(seed)
        process = self._start()
        process.stdin.write(
            f"CSIM {_cells(board, blanks)} {rack} {unseen_text} {int(observation['bag_size'])} "
            f"{candidates or self.candidates} {self.plies if plies is None else plies} "
            f"{iterations or self.iterations} {seed}\n")
        process.stdin.flush()
        header = process.stdout.readline()
        if not header.startswith("CSIM "):
            raise RuntimeError(f"CSIM: {header.strip()} {process.stdout.readline().strip()}")
        rows = []
        for _ in range(int(header.split()[1])):
            parts = process.stdout.readline().split()
            static, mean, se = (float(x) for x in parts[-3:])
            if parts[0] == "P":
                move = Move()
            elif parts[0] == "E":
                move = Move("exchange", exchange=parts[1])
            else:
                r, c, d, word, b, _score = parts[:6]
                offsets = () if b == "-" else tuple(int(x) for x in b.split(","))
                r, c, d = int(r), int(c), int(d)
                if d == 1 and np.any(board):
                    r, c, d, word, offsets = _across_if_single(board, r, c, word, offsets)
                move = Move("place", r, c, d, word, offsets)
            rows.append({"move": move, "static": static, "mean": mean, "se": se})
        if process.stdout.readline().strip() != "END":
            raise RuntimeError("CSIM: malformed answer")
        return rows

    def choose(self, observation: dict, moves: tuple[ScoredMove, ...]) -> int:
        """Index into ``moves`` of the simulated best (the best static move if unmatched)."""
        info = InformationState(observation, ())
        rows = self.simulate(observation, unseen_counts(info))
        board = np.asarray(observation["board"]).reshape(15, 15)
        index = {move_key(board, m.move): i for i, m in enumerate(moves)}
        for row in sorted(rows, key=lambda r: -r["mean"]):
            i = index.get(move_key(board, row["move"]))
            if i is not None:
                return i
        raise RuntimeError("CSIM: no simulated move is legal here")

    def close(self):
        if self._process is not None and self._process.poll() is None:
            self._process.stdin.close()
            self._process.wait(timeout=10)

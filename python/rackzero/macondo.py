"""Macondo (github.com/domino14/macondo) as an evaluation opponent.

A persistent ``rzbridge`` process (a small Go program built in the Macondo tree,
see scripts/macondo_setup.md) reads one CGP position per line and answers with
Macondo's chosen move. Bots: "simming" (Monte Carlo sim + exact endgame and
pre-endgame solvers, Macondo's strong bot) and "hasty" (static equity: score +
Macondo's leave values).

The bridge sees what the acting player sees: the board, its own rack and both
scores. With the bag empty the opponent's rack is exactly the unseen tiles and is
passed; otherwise a random rack of the opponent's size is drawn from the unseen
tiles so the bag count is right (Macondo does not use it in analysis unless
told to, so no information leaks).

Environment: MACONDO_BRIDGE (path to rzbridge), MACONDO_DATA_PATH (data directory
holding lexica/gaddag/NWLWOW24.kwg and NWLWOW24.klv2 (the WOW24 word list; the NWL prefix tells Macondo it is English)), MACONDO_THREADS (default 1).
"""

from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path

import numpy as np

from scrabble_gym.environment import ALPHABET, Move, ScoredMove

DEFAULT_BRIDGE = Path.home() / "engines" / "macondo" / "bin" / "rzbridge"
DEFAULT_DATA = Path.home() / "engines" / "mdata"


def macondo_available() -> bool:
    return Path(os.environ.get("MACONDO_BRIDGE", DEFAULT_BRIDGE)).is_file()


def position_cgp(observation: dict, rng: np.random.Generator, lexicon: str = "NWLWOW24") -> str:
    from rackzero.game import DISTRIBUTION, board_counts
    board, blanks = observation["board"], observation["board_blanks"]
    rows = []
    for r in range(15):
        out, run = [], 0
        for c in range(15):
            code = int(board[r, c])
            if not code:
                run += 1
                continue
            if run:
                out.append(str(run))
                run = 0
            letter = ALPHABET[code - 1]
            out.append(letter.lower() if blanks[r, c] else letter)
        if run:
            out.append(str(run))
        rows.append("".join(out))
    rack_counts = np.asarray(observation["rack"], dtype=np.int64)
    rack = "".join(letter * int(n) for letter, n in zip(ALPHABET, rack_counts))
    unseen = DISTRIBUTION - board_counts(observation) - rack_counts
    if np.any(unseen < 0):
        raise ValueError("Observation violates tile conservation")
    pool = [i for i, n in enumerate(unseen) for _ in range(int(n))]
    size = int(observation["opponent_rack_size"])
    if int(observation["bag_size"]) == 0:
        chosen = pool
    else:
        chosen = list(rng.choice(pool, size=min(size, len(pool)), replace=False)) if pool else []
    opp = "".join(sorted(ALPHABET[i] for i in chosen))
    player = int(observation["player"])
    scores = observation["scores"]
    return (f"{'/'.join(rows)} {rack.replace('?', '?')}/{opp} "
            f"{int(scores[player])}/{int(scores[1 - player])} {int(observation['scoreless_turns'])} "
            f"lex {lexicon};")


def parse_move(line: str) -> Move:
    parts = line.split()
    if parts[0] == "PASS":
        return Move("pass")
    if parts[0] == "EXCH":
        return Move("exchange", exchange="".join(sorted(parts[1].upper().replace(".", "?"))))
    if parts[0] == "PLACE":
        row, col, direction, word, blanks = int(parts[1]), int(parts[2]), int(parts[3]), parts[4], parts[5]
        idx = () if blanks == "-" else tuple(int(i) for i in blanks.split(","))
        return Move("place", row, col, direction, word, idx)
    raise RuntimeError(f"Macondo: {line}")


class MacondoEngine:
    """A persistent Macondo bot process for the WOW24 lexicon."""

    def __init__(self, bot: str = "simming", threads: int | None = None, seed: int = 0):
        self.bot = bot
        self.threads = int(threads or os.environ.get("MACONDO_THREADS", 1))
        self.executable = Path(os.environ.get("MACONDO_BRIDGE", DEFAULT_BRIDGE))
        if not self.executable.is_file():
            raise FileNotFoundError(f"Macondo bridge not built: {self.executable}")
        self.rng = np.random.default_rng(seed)
        self._lock = threading.Lock()
        self._process = None
        self.calls = 0
        self.unmatched = 0

    def _start(self):
        if self._process is None or self._process.poll() is not None:
            env = dict(os.environ)
            env.setdefault("MACONDO_DATA_PATH", str(DEFAULT_DATA))
            env.setdefault("MACONDO_LEXICON_FETCH", "false")
            self._process = subprocess.Popen(
                [str(self.executable), "-bot", self.bot, "-threads", str(self.threads)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, bufsize=1, env=env)
        return self._process

    def best(self, observation: dict) -> Move:
        request = position_cgp(observation, self.rng)
        with self._lock:
            process = self._start()
            process.stdin.write(request + "\n")
            process.stdin.flush()
            line = process.stdout.readline()
        if not line:
            raise RuntimeError("Macondo bridge exited")
        self.calls += 1
        return parse_move(line.strip())

    def choose(self, observation: dict, moves: tuple[ScoredMove, ...]) -> int:
        from rackzero.quackle import move_key
        move = self.best(observation)
        board = observation["board"]
        key = move_key(board, move)
        for i, m in enumerate(moves):
            if move_key(board, m.move) == key:
                return i
        # Not a legal move here (e.g. a word our lexicon lacks): play the best-scoring move.
        self.unmatched += 1
        return int(np.argmax([m.score for m in moves]))

    def close(self):
        if self._process is not None:
            try:
                self._process.stdin.close()
                self._process.kill()
            except OSError:
                pass
            self._process = None

    def __del__(self):
        self.close()

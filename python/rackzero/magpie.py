"""MAGPIE (github.com/jvc56/MAGPIE) as an evaluation opponent.

MAGPIE is the C successor of Macondo. Through its shared library (bin/libmagpie.so,
`make libmagpie`) this module plays, by game phase, as MAGPIE's own PlayChooser
does: Monte Carlo simulation (`gs -`, opponent rack unknown) while the bag holds
more than 4 tiles, the pre-endgame solver (`peg all`) with 1 to 4 tiles in the
bag, and the endgame solver with the bag empty. Each search gets
``seconds`` (MAGPIE_SECONDS, default 10) of one thread (MAGPIE_THREADS), with an
endgame transposition table of MAGPIE_TTFRACTION (default 0.005) of physical RAM.

The engine sees what the acting player sees. With tiles in the bag the CGP gets a
random opponent rack of the right size drawn from the unseen tiles, so the bag
count is right; the sim is told to ignore it ('-') and the pre-endgame solver
computes the unseen pool itself. With the bag empty the opponent rack is exactly
the unseen tiles.

Environment: MAGPIE_ROOT (default ~/engines/MAGPIE, holding bin/libmagpie.so and
data/ with lexica/NWLWOW24.kwg, .klv2, .wmp and strategy files).
"""

from __future__ import annotations

import ctypes
import os
import re
from pathlib import Path

import numpy as np

from scrabble_gym.environment import Move, ScoredMove

DEFAULT_ROOT = Path.home() / "engines" / "MAGPIE"
LEXICON = "NWLWOW24"
_COORD = re.compile(r"^(\d+)([A-O])$|^([A-O])(\d+)$")


def magpie_available() -> bool:
    return (Path(os.environ.get("MAGPIE_ROOT", DEFAULT_ROOT)) / "bin" / "libmagpie.so").is_file()


def parse_ucgi(coord: str, tiles: str) -> Move:
    """'8G QI', 'M4 IdEALIZ(E)', '(exch Q)', '(Pass)' -> Move."""
    match = _COORD.match(coord)
    if not match:
        raise ValueError(f"bad coordinate {coord!r}")
    if match.group(1):
        row, col, direction = int(match.group(1)) - 1, ord(match.group(2)) - 65, 0
    else:
        row, col, direction = int(match.group(4)) - 1, ord(match.group(3)) - 65, 1
    word, blanks, through = [], [], False
    for ch in tiles:
        if ch == "(":
            through = True
        elif ch == ")":
            through = False
        else:
            if ch.islower() and not through:
                blanks.append(len(word))
            word.append(ch.upper())
    return Move("place", row, col, direction, "".join(word), tuple(blanks))


def parse_line(line: str) -> Move:
    """One ranked move line ('1:  8G QI  AENST 22 ...' or '(exch Q)' / '(Pass)' forms)."""
    text = re.sub(r"^\s*\d+:\s*", "", line)
    low = text.lower()
    if low.startswith("(pass") or low.startswith("pass"):
        return Move("pass")
    m = re.match(r"\(exch ([A-Za-z?]+)\)", text)
    if m:
        letters = "".join("?" if c == "?" else c.upper() for c in m.group(1))
        return Move("exchange", exchange="".join(sorted(letters)))
    coord, tiles = text.split()[:2]
    return parse_ucgi(coord, tiles)


class MagpieEngine:
    def __init__(self, seconds: float | None = None, threads: int | None = None, seed: int = 0,
                 leaves: str | None = None, root: str | Path | None = None):
        # leaves: name of a leave table (data/lexica/<leaves>.klv2) to use instead of the
        # lexicon's own, e.g. Corvid's probed leaves (scripts/corvid_leaves.py).
        self.root = Path(root or os.environ.get("MAGPIE_ROOT", DEFAULT_ROOT))
        self.leaves = leaves
        self.seconds = float(seconds or os.environ.get("MAGPIE_SECONDS", 10))
        self.threads = int(threads or os.environ.get("MAGPIE_THREADS", 1))
        self.rng = np.random.default_rng(seed)
        self._mp = None
        self.calls = 0
        self.unmatched = 0
        self.last_output = ""

    def _start(self):
        if self._mp is not None:
            return
        lib = ctypes.CDLL(str(self.root / "bin" / "libmagpie.so"))
        lib.magpie_create.restype = ctypes.c_void_p
        lib.magpie_create.argtypes = [ctypes.c_char_p]
        lib.magpie_destroy.argtypes = [ctypes.c_void_p]
        lib.magpie_run_sync.restype = ctypes.c_int
        lib.magpie_run_sync.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.magpie_get_last_command_output.restype = ctypes.c_void_p
        lib.magpie_get_last_command_output.argtypes = [ctypes.c_void_p]
        lib.magpie_get_and_clear_error.restype = ctypes.c_void_p
        lib.magpie_get_and_clear_error.argtypes = [ctypes.c_void_p]
        lib.magpie_free_string.argtypes = [ctypes.c_void_p]
        self._lib = lib
        self._mp = lib.magpie_create(str(self.root / "data").encode())
        t = self.seconds
        # MAGPIE sizes its endgame transposition table as a fraction of physical RAM
        # (default 0.125, ~12 GB here per process); one thread for a few seconds
        # needs far less, and many parallel engines would exhaust memory.
        tt = float(os.environ.get("MAGPIE_TTFRACTION", 0.005))
        self._run(f"set -lex {LEXICON} -threads {self.threads} -tlim {t:g} -pegtlim {t:g} "
                  f"-etlim {t:g} -numplays 100 -ttfraction {tt:g}"
                  + (f" -leaves {self.leaves}" if self.leaves else ""))

    def _take(self, ptr) -> str:
        if not ptr:
            return ""
        text = ctypes.cast(ptr, ctypes.c_char_p).value.decode("utf-8", "replace")
        self._lib.magpie_free_string(ptr)
        return text

    def _run(self, command: str) -> str:
        code = self._lib.magpie_run_sync(self._mp, command.encode())
        out = self._take(self._lib.magpie_get_last_command_output(self._mp))
        if code != 0:
            error = self._take(self._lib.magpie_get_and_clear_error(self._mp))
            raise RuntimeError(f"MAGPIE {command[:40]!r}: {error or out}")
        return out

    def best(self, observation: dict) -> Move:
        from rackzero.macondo import position_cgp
        self._start()
        cgp = position_cgp(observation, self.rng, lexicon=LEXICON).replace("lex ", "-lex ")
        self._run("cgp " + cgp.rstrip(";"))
        bag = int(observation["bag_size"])
        if bag == 0:
            out = self._run("endgame")
        elif bag <= 4:
            out = self._run("peg all")
        else:
            out = self._run("gs -")
        self.last_output = out
        self.calls += 1
        return self._first_move(out, bag)

    @staticmethod
    def _first_move(out: str, bag: int) -> Move:
        for line in out.splitlines():
            m = re.match(r"^Best Move\s+(.*)$", line)   # pre-endgame solver
            if m:
                return parse_line(m.group(1))
        lines = out.splitlines()
        for i, line in enumerate(lines):               # endgame solver: first row of its table
            if line.startswith("Play ") and i + 1 < len(lines) and lines[i + 1].strip():
                return parse_line(lines[i + 1].strip())
        for line in lines:
            if re.match(r"^\s*1:\s", line):
                return parse_line(line)
        raise RuntimeError(f"MAGPIE gave no move (bag {bag}): {out[:400]!r}")

    def choose(self, observation: dict, moves: tuple[ScoredMove, ...]) -> int:
        from rackzero.quackle import move_key
        move = self.best(observation)
        board = observation["board"]
        key = move_key(board, move)
        for i, m in enumerate(moves):
            if move_key(board, m.move) == key:
                return i
        self.unmatched += 1
        return int(np.argmax([m.score for m in moves]))

    def close(self):
        if self._mp is not None:
            self._lib.magpie_destroy(self._mp)
            self._mp = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

"""Quackle's static player as a teacher and evaluation opponent.

``QuackleEngine`` keeps one native bridge process (``quackle_bridge --serve``)
alive and asks it for its best moves by static equity (score + rack-leave
value). It sees exactly what the acting player sees: the board, its own rack
and the bag size. Its moves are matched to the Java engine's legal moves, so the
Java rules engine stays the authority on legality and scoring.

With ``sim_seconds`` > 0 it plays Quackle's championship player instead (Smart
Bogowin: 2-ply simulation over sampled opponent racks and draws, chosen by win
probability; exact endgame player when the bag is empty), given the true unseen
tiles and both scores, with that many seconds per turn. The bridge seeds its own
random numbers, so simulation games are not reproducible move for move.

Requires a local Quackle build (``python -m scrabble_gym.quackle_build``).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import threading

import numpy as np

from scrabble_gym.environment import ALPHABET, DIRECTIONS, Move, ScoredMove


def _root() -> Path:
    from scrabble_gym.build import ROOT
    return ROOT


def _target() -> Path:
    return _root() / "target" / "quackle"


def quackle_available() -> bool:
    manifest = _target() / "manifest.json"
    if not manifest.is_file():
        return False
    executable = _root() / json.loads(manifest.read_text(encoding="utf-8"))["executable"]
    return executable.is_file()


def lexicon_dawg(words: frozenset[str]) -> Path:
    """Quackle DAWG for exactly ``words`` (built once, cached by content hash)."""
    from scrabble_gym.quackle_build import build_lexicon

    text = "\n".join(sorted(words)) + "\n"
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    directory = _target() / "lexicons" / digest
    dawg = directory / "words.dawg"
    if not dawg.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as temporary:
            source = Path(temporary) / "words.txt"
            source.write_text(text, encoding="utf-8")
            built = Path(temporary) / "words.dawg"
            count = build_lexicon(source, built)
            if count != len(words):
                raise ValueError("Quackle lexicon dropped words outside its supported format")
            built.replace(dawg)
    return dawg


SIM_SECONDS_ENV = "RACKZERO_QUACKLE_SECONDS"


def sim_seconds_from_env(default: int = 5) -> int:
    """Seconds per turn for the ``quackle-sim`` opponent (evaluate.py --quackle-seconds)."""
    return int(os.environ.get(SIM_SECONDS_ENV, default))


def position_text(observation: dict, sim: bool = False) -> str:
    """One bridge request line from the acting player's observation (with the
    unseen tiles and both scores for the simulating player)."""
    board, blanks = observation["board"], observation["board_blanks"]
    cells = []
    for r in range(15):
        for c in range(15):
            code = int(board[r, c])
            if not code:
                cells.append(".")
            else:
                letter = ALPHABET[code - 1]
                cells.append(letter.lower() if blanks[r, c] else letter)
    rack = "".join(letter * int(n) for letter, n in zip(ALPHABET, observation["rack"]))
    text = f"{''.join(cells)} {rack} {int(observation['bag_size'])}"
    if sim:
        from rackzero.game import DISTRIBUTION, board_counts
        unseen = DISTRIBUTION - board_counts(observation) - np.asarray(observation["rack"])
        if np.any(unseen < 0):
            raise ValueError("Observation violates tile conservation")
        letters = "".join(letter * int(n) for letter, n in zip(ALPHABET, unseen))
        player = int(observation["player"])
        scores = observation["scores"]
        text += f" {letters or '-'} {int(scores[player])} {int(scores[1 - player])}"
    return text


def move_key(board: np.ndarray, move: Move) -> tuple:
    """Representation-independent identity of a move (tiles placed, or tiles exchanged)."""
    if move.kind == "pass":
        return ("pass",)
    if move.kind == "exchange":
        return ("exchange", "".join(sorted(move.exchange)))
    dr, dc = DIRECTIONS[move.direction]
    placed = []
    for i, letter in enumerate(move.word):
        r, c = move.row + dr * i, move.col + dc * i
        if not board[r, c]:
            placed.append((r, c, letter, i in move.blanks))
    return ("place", frozenset(placed))


def _parse(lines: list[str], rack: str) -> list[tuple[tuple, float, int]]:
    """Bridge output blocks -> [(move key, equity, score)] in equity order."""
    result, i = [], 0
    if lines and lines[0].startswith("MOVES "):
        i = 1
    equity = float("nan")
    while i < len(lines):
        header = lines[i].split()
        if header[0] == "EQUITY":
            equity = float(header[1])
            i += 1
        elif header[0] == "PASS":
            result.append((("pass",), equity, 0))
            i += 1
        elif header[0] == "EXCHANGE":
            letters = "".join(rack[int(j)] for j in header[2:])
            result.append((("exchange", "".join(sorted(letters))), equity, 0))
            i += 1
        elif header[0] == "PLACE":
            score, equity, count = int(header[1]), float(header[2]), int(header[3])
            placed = []
            for line in lines[i + 1:i + 1 + count]:
                r, c, _, letter, blank = line.split()
                placed.append((int(r), int(c), letter, blank == "1"))
            result.append((("place", frozenset(placed)), equity, score))
            i += 1 + count
        else:
            raise RuntimeError(f"Unexpected Quackle output line {lines[i]!r}")
    return result


def _across_if_single(board, r, c, word, offsets):
    """A one-tile play forms words both ways; the Python generator lists it as its
    across word whenever there is one (direction 0 is searched first). Quackle may
    list the down word: rewrite it as the across word in that case."""
    new = [i for i in range(len(word)) if not board[r + i, c]]
    if len(new) != 1:
        return r, c, 1, word, offsets
    row, col = r + new[0], c
    if not ((col > 0 and board[row, col - 1]) or (col < 14 and board[row, col + 1])):
        return r, c, 1, word, offsets
    start = col
    while start > 0 and board[row, start - 1]:
        start -= 1
    end = col
    while end < 14 and board[row, end + 1]:
        end += 1
    across = "".join(word[new[0]] if j == col else ALPHABET[int(board[row, j]) - 1]
                     for j in range(start, end + 1))
    return row, start, 0, across, ((col - start,) if offsets else ())


class QuackleMoveGenerator:
    """Rules only: every legal placement and its score from Quackle's C++ generator
    (``quackle_bridge --movegen``), plus exchanges and the pass from the Python
    generator, i.e. the same move set as ``rackzero.game.movegen.generate`` (tested)
    several times faster. No Quackle evaluation is involved: placements come back
    unranked, as data."""

    def __init__(self, words: frozenset[str]):
        if not quackle_available():
            raise FileNotFoundError("Quackle is not built; run python -m scrabble_gym.quackle_build")
        manifest = json.loads((_target() / "manifest.json").read_text(encoding="utf-8"))
        self.root = _root()
        self.executable = (self.root / manifest["executable"]).resolve()
        self.dawg = lexicon_dawg(words)
        self._process = None

    def _start(self):
        if self._process is None or self._process.poll() is not None:
            self._process = subprocess.Popen(
                [str(self.executable), str(self.dawg.relative_to(self.root)), "--serve", "--movegen"],
                cwd=self.root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1)
        return self._process

    def generate(self, board: np.ndarray, blanks: np.ndarray, rack_counts, bag_size: int):
        from rackzero.game.movegen import tail_moves
        cells = "".join("." if not board[r, c] else
                        (ALPHABET[int(board[r, c]) - 1].lower() if blanks[r, c]
                         else ALPHABET[int(board[r, c]) - 1])
                        for r in range(15) for c in range(15))
        counts = [int(x) for x in rack_counts]
        rack = "".join(letter * n for letter, n in zip(ALPHABET, counts))
        moves = []
        if rack:
            process = self._start()
            process.stdin.write(f"{cells} {rack} {int(bag_size)}\n")
            process.stdin.flush()
            header = process.stdout.readline()
            if not header.startswith("MOVES "):
                raise RuntimeError(f"Quackle movegen: {header.strip()} {process.stdout.readline().strip()}")
            empty = not np.any(board)
            for _ in range(int(header.split()[1])):
                r, c, d, word, b, score = process.stdout.readline().split()
                offsets = () if b == "-" else tuple(int(x) for x in b.split(","))
                r, c, d, score = int(r), int(c), int(d), int(score)
                if d == 1 and not empty:
                    r, c, d, word, offsets = _across_if_single(board, r, c, word, offsets)
                moves.append(ScoredMove(Move("place", r, c, d, word, offsets), score))
                if empty:   # Quackle lists one orientation of each opening; both are legal
                    moves.append(ScoredMove(Move("place", c, r, 1 - d, word, offsets), score))
            if process.stdout.readline().strip() != "END":
                raise RuntimeError("Quackle movegen: malformed answer")
        moves.extend(tail_moves(dict(zip(ALPHABET, counts)), int(bag_size)))
        return tuple(moves)

    def shortlist(self, board: np.ndarray, blanks: np.ndarray, rack_counts, bag_size: int,
                  limit: int, mode: str):
        """``rackzero.search.shortlist(generate(...), limit, ..., mode)`` computed in C++
        (same rules; ties may break differently, placements being in a neutral order)."""
        from rackzero.search import shortlist
        if not np.any(board) or not int(np.sum(rack_counts)):
            moves = self.generate(board, blanks, rack_counts, bag_size)
            obs = {"rack": np.asarray(rack_counts, dtype=np.int64), "board": board}
            return shortlist(moves, limit, obs, mode)
        cells = "".join("." if not board[r, c] else
                        (ALPHABET[int(board[r, c]) - 1].lower() if blanks[r, c]
                         else ALPHABET[int(board[r, c]) - 1])
                        for r in range(15) for c in range(15))
        rack = "".join(letter * int(n) for letter, n in zip(ALPHABET, rack_counts))
        process = self._start()
        process.stdin.write(f"{cells} {rack} {int(bag_size)} {int(limit)} {mode}\n")
        process.stdin.flush()
        header = process.stdout.readline()
        if not header.startswith("MOVES "):
            raise RuntimeError(f"Quackle shortlist: {header.strip()} {process.stdout.readline().strip()}")
        moves = []
        for _ in range(int(header.split()[1])):
            parts = process.stdout.readline().split()
            if parts[0] == "P":
                moves.append(ScoredMove(Move(), 0))
            elif parts[0] == "E":
                moves.append(ScoredMove(Move("exchange", exchange=parts[1]), 0))
            else:
                r, c, d, word, b, score = parts
                offsets = () if b == "-" else tuple(int(x) for x in b.split(","))
                r, c, d = int(r), int(c), int(d)
                if d == 1:
                    r, c, d, word, offsets = _across_if_single(board, r, c, word, offsets)
                moves.append(ScoredMove(Move("place", r, c, d, word, offsets), int(score)))
        if process.stdout.readline().strip() != "END":
            raise RuntimeError("Quackle shortlist: malformed answer")
        return tuple(moves)

    def solve_endgame(self, board: np.ndarray, blanks: np.ndarray, rack_counts, opponent_counts,
                      scoreless: int, width: int, depth: int, nodes: int):
        """The bridge's endgame solver (bag empty, both racks known): (value, move,
        depth reached, exact), value = final spread change from now for the side to
        move; exact = the search reached every line's end at full width."""
        cells = "".join("." if not board[r, c] else
                        (ALPHABET[int(board[r, c]) - 1].lower() if blanks[r, c]
                         else ALPHABET[int(board[r, c]) - 1])
                        for r in range(15) for c in range(15))
        rack = "".join(letter * int(n) for letter, n in zip(ALPHABET, rack_counts))
        opp = "".join(letter * int(n) for letter, n in zip(ALPHABET, opponent_counts)) or "-"
        process = self._start()
        process.stdin.write(f"SOLVE {cells} {rack} {opp} {int(scoreless)} {int(width)} "
                            f"{int(depth)} {int(nodes)}\n")
        process.stdin.flush()
        header = process.stdout.readline().split()
        if not header or header[0] != "BEST":
            raise RuntimeError(f"Quackle endgame solver: {' '.join(header)} {process.stdout.readline().strip()}")
        parts = process.stdout.readline().split()
        if parts[0] == "P":
            move = Move()
        else:
            r, c, d, word, b, _ = parts
            offsets = () if b == "-" else tuple(int(x) for x in b.split(","))
            r, c, d = int(r), int(c), int(d)
            if d == 1:
                r, c, d, word, offsets = _across_if_single(board, r, c, word, offsets)
            move = Move("place", r, c, d, word, offsets)
        if process.stdout.readline().strip() != "END":
            raise RuntimeError("Quackle endgame solver: malformed answer")
        return float(header[1]), move, int(header[2]), len(header) > 4 and header[4] == "1"

    def close(self):
        if self._process is not None:
            try:
                self._process.stdin.close()
                self._process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self._process.kill()
                self._process.wait()
            self._process.stdout.close()
            self._process = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class QuackleEngine:
    """A persistent Quackle static-player (or, with ``sim_seconds``, championship
    player) process for one lexicon."""

    def __init__(self, words: frozenset[str], top: int = 10, sim_seconds: int = 0):
        if not quackle_available():
            raise FileNotFoundError("Quackle is not built; run python -m scrabble_gym.quackle_build")
        manifest = json.loads((_target() / "manifest.json").read_text(encoding="utf-8"))
        root = _root()
        self.executable = (root / manifest["executable"]).resolve()
        self.dawg = lexicon_dawg(words)
        self.top = int(top)
        self.sim_seconds = int(sim_seconds)
        self.revision = manifest.get("revision")
        self._lock = threading.Lock()
        self._process = None
        self.calls = 0
        self.unmatched = 0

    def _start(self):
        if self._process is None or self._process.poll() is not None:
            root = _root()
            self._process = subprocess.Popen(
                [str(self.executable), str(self.dawg.relative_to(root)), "--serve",
                 "--top", str(self.top)]
                + (["--sim", str(self.sim_seconds)] if self.sim_seconds > 0 else []),
                cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)
        return self._process

    def ranked(self, observation: dict) -> list[tuple[tuple, float, int]]:
        """Quackle's best moves for the acting player: [(move key, equity, score)]."""
        request = position_text(observation, self.sim_seconds > 0)
        rack = request.split()[1]
        with self._lock:
            process = self._start()
            process.stdin.write(request + "\n")
            process.stdin.flush()
            lines = []
            while True:
                line = process.stdout.readline()
                if not line:
                    error = process.stderr.read()
                    raise RuntimeError(f"Quackle bridge exited: {error.strip()[:500]}")
                line = line.rstrip("\r\n")
                if line == "END":
                    break
                lines.append(line)
        self.calls += 1
        if lines and lines[0].startswith("ERROR"):
            raise RuntimeError(f"Quackle: {lines[0][6:]}")
        return _parse(lines, rack)

    def rank_legal(self, observation: dict, moves: tuple[ScoredMove, ...]):
        """Quackle's ranked moves as indices into ``moves``: [(index, equity)], best first.

        Raises if Quackle's best move is not a legal Java move with the same score.
        """
        board = observation["board"]
        index = {move_key(board, m.move): i for i, m in enumerate(moves)}
        ranked = []
        for position, (key, equity, score) in enumerate(self.ranked(observation)):
            i = index.get(key)
            if i is None or (key[0] == "place" and moves[i].score != score):
                if position == 0:
                    raise RuntimeError("Quackle's choice is not a legal move with the same score")
                self.unmatched += 1
                continue
            ranked.append((i, equity))
        return ranked

    def choose(self, observation: dict, moves: tuple[ScoredMove, ...]) -> int:
        return self.rank_legal(observation, moves)[0][0]

    def close(self):
        if self._process is not None:
            try:
                self._process.stdin.close()
                self._process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self._process.kill()
                self._process.wait()
            for stream in (self._process.stdout, self._process.stderr):
                stream.close()
            self._process = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

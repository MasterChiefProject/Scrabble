"""Local (loopback-only) server for the browser demo with Corvid and championship Quackle.

Serves docs/ like scrabble_gym.quackle_server (and its Quackle static endpoint, when the
native bridge is built) and adds:

  GET  /api/agents               which of corvid / champ are available
  POST /api/corvid/move          Corvid (RackZero checkpoint, network + its endgame search)
  POST /api/champ/move           Quackle's championship player (Smart Bogowin, simulation)

Both agents play the browser's word list (docs/words.txt), so the page's own validation
accepts their moves. Corvid was trained on WOW24, so here it ranks words it never saw in
training; its rack and board judgement carry over.

  python scripts/corvid_server.py --port 8765 [--checkpoint PATH] [--champ-seconds 20]
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import logging
from pathlib import Path
import sys
import threading
from urllib.parse import urlsplit

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from scrabble_gym import quackle_server as qs  # noqa: E402

LOG = logging.getLogger("corvid_server")
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ?"
DEFAULT_CHECKPOINT = ROOT / "runs/tdxwin-20261127-170251/checkpoints/iteration_0050.pt"


def _int(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}")
    return value


class Agents:
    def __init__(self, checkpoint: Path, champ_seconds: int):
        import torch
        torch.set_num_threads(2)
        from rackzero.checkpoints import checkpoint_config, load_checkpoint, model_from_checkpoint
        from rackzero.evaluation import evaluation_search_config
        from rackzero.game import Simulator
        from rackzero.models.networks import NetworkEvaluator
        from scrabble_gym.environment import load_words
        self.words = frozenset(load_words(qs.DOCS / "words.txt"))
        self.simulator = Simulator(self.words)
        self.trie = self.simulator._template._trie
        self.cache = self.simulator._board_cache
        ck = load_checkpoint(checkpoint)
        self.net = NetworkEvaluator(model_from_checkpoint(ck, "best_model")).eval()
        self.search_config = evaluation_search_config(checkpoint_config(ck).search)
        self.checkpoint = checkpoint
        self.champ_seconds = champ_seconds
        self.champ = None
        self.champ_error = None
        try:
            from rackzero.quackle import QuackleEngine
            self.champ = QuackleEngine(self.words, sim_seconds=champ_seconds)
        except Exception as error:  # Quackle not built
            self.champ_error = str(error)
        self.locks = {"corvid": threading.Lock(), "champ": threading.Lock()}

    # --- browser position -> RackZero observation --------------------------------------
    def observation(self, position: dict):
        from rackzero.game import InformationState
        if not isinstance(position, dict):
            raise ValueError("Send a JSON object")
        core = {k: position.get(k) for k in ("board", "rack", "bagSize")}
        qs.validate_position(core)
        scores = position.get("scores")
        if not (isinstance(scores, list) and len(scores) == 2):
            raise ValueError("scores must be [own, opponent]")
        board = np.zeros((15, 15), dtype=np.int64)
        blanks = np.zeros((15, 15), dtype=bool)
        for r, row in enumerate(core["board"]):
            for c, tile in enumerate(row):
                if tile is not None:
                    board[r, c] = ALPHABET.index(tile["letter"]) + 1
                    blanks[r, c] = tile["blank"]
        rack = np.zeros(27, dtype=np.int64)
        for tile in core["rack"]:
            rack[26 if tile["blank"] else ALPHABET.index(tile["letter"])] += 1
        obs = {"board": board, "board_blanks": blanks, "rack": rack,
               "scores": np.array([_int(scores[0], 0, 5000, "score"), _int(scores[1], 0, 5000, "score")]),
               "player": 0, "bag_size": core["bagSize"],
               "opponent_rack_size": _int(position.get("opponentRackSize", 7), 0, 7, "opponentRackSize"),
               "scoreless_turns": _int(position.get("scorelessTurns", 0), 0, 12, "scorelessTurns"),
               "turn": _int(position.get("turn", 0), 0, 400, "turn")}
        return InformationState(obs)

    def legal(self, obs):
        from rackzero.game.movegen import generate
        return generate(obs["board"], obs["board_blanks"], obs["rack"], int(obs["bag_size"]),
                        self.trie, self.cache)

    # --- RackZero move -> browser action -----------------------------------------------
    @staticmethod
    def action(position: dict, scored) -> dict:
        from scrabble_gym.environment import DIRECTIONS
        move, rack = scored.move, position["rack"]
        if move.kind == "pass":
            return {"kind": "pass"}
        used = set()

        def take(letter):
            for i, tile in enumerate(rack):
                if i not in used and tile["letter"] == letter:
                    used.add(i)
                    return i
            raise RuntimeError(f"Move needs a {letter} that is not on the rack")

        if move.kind == "exchange":
            return {"kind": "exchange", "rackIndexes": [take(ch) for ch in move.exchange]}
        dr, dc = DIRECTIONS[move.direction]
        placements = []
        for i, ch in enumerate(move.word):
            r, c = move.row + dr * i, move.col + dc * i
            if position["board"][r][c] is not None:
                continue
            blank = i in move.blanks
            placements.append({"row": r, "col": c, "rackIndex": take("?" if blank else ch),
                               "tile": {"letter": ch, "points": 0 if blank else qs.POINTS[ch],
                                        "blank": blank}})
        return {"kind": "place", "placements": placements, "score": int(scored.score)}

    def choose(self, agent: str, position: dict) -> dict:
        info = self.observation(position)
        moves = self.legal(info.observation)
        if not moves:
            return {"kind": "pass"}
        lock = self.locks[agent]
        if not lock.acquire(blocking=False):
            raise BlockingIOError(f"{agent} is busy with another request; retry shortly")
        try:
            if agent == "corvid":
                from rackzero.search import Search
                search = Search(self.simulator, self.net, self.search_config, np.random.default_rng())
                result = search.run(info, moves=moves)
                index = (result.selected if result.selected is not None
                         else int(np.argmax(result.policy)))
                chosen = result.moves[index]
            else:
                if self.champ is None:
                    raise RuntimeError(f"Quackle championship unavailable: {self.champ_error}")
                chosen = moves[self.champ.choose(info.observation, moves)]
        finally:
            lock.release()
        return self.action(position, chosen)


class Server(qs.QuackleServer):
    def __init__(self, address, bridge, agents: Agents):
        self.agents = agents
        self.bridge_error = None
        super().__init__(address, bridge)


class Handler(qs.Handler):
    def do_GET(self):
        if urlsplit(self.path).path == "/api/quackle" and self.server.bridge is None:
            if self._local_request():
                self._json(503, {"available": False, "error": self.server.bridge_error or "not built"})
            return
        if urlsplit(self.path).path == "/api/agents":
            if not self._local_request():
                return
            a = self.server.agents
            self._json(200, {
                "corvid": {"available": True, "label": f"Corvid ({a.checkpoint.stem.replace('_', ' ')})"},
                "champ": {"available": a.champ is not None, "seconds": a.champ_seconds,
                          "error": a.champ_error},
            })
            return
        super().do_GET()

    def do_POST(self):
        path = urlsplit(self.path).path
        agent = {"/api/corvid/move": "corvid", "/api/champ/move": "champ"}.get(path)
        if agent is None:
            return super().do_POST()
        if not self._local_request():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= qs.MAX_BODY:
                raise ValueError("Invalid request length")
            position = json.loads(self.rfile.read(length))
            action = self.server.agents.choose(agent, position)
        except (ValueError, KeyError, TypeError, UnicodeDecodeError) as error:
            LOG.warning("Rejected %s request: %s", agent, error)
            self._json(400, {"error": str(error)})
        except BlockingIOError as error:
            self._json(429, {"error": str(error)})
        except Exception as error:  # engine failures
            LOG.exception("%s request failed", agent)
            self._json(503, {"error": str(error)})
        else:
            self._json(200, {"action": action})

    def setup(self):
        super().setup()
        self.connection.settimeout(120)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--champ-seconds", type=int, default=20)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    bridge, bridge_error = None, None
    try:
        bridge = qs.QuackleBridge()
    except Exception as error:
        bridge_error = str(error)
        LOG.warning("Quackle static unavailable: %s", error)
    agents = Agents(args.checkpoint, args.champ_seconds)
    server = Server(("127.0.0.1", args.port), bridge, agents)
    server.bridge_error = bridge_error
    server.RequestHandlerClass = Handler
    print(f"Corvid demo: http://127.0.0.1:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

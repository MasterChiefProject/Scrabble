"""Sampled-chance PUCT, determinization, and single-observer information-set search."""

from dataclasses import dataclass, field
import math
import os

import numpy as np

from rackzero.belief import RackBelief, draw_probability
from rackzero.game import POINTS, InformationState, Simulator, World, used_tiles
from scrabble_gym.environment import ScoredMove


METHODS = ("stochastic", "pimc", "ismcts", "belief", "neural_determinization")
ROOT_SELECTIONS = ("puct", "gumbel", "crn", "q")
CRN_LEAVES = ("value", "margin", "spread", "equity", "q", "qraw", "marginraw")
SHORTLISTS = ("score", "mixed")


@dataclass(frozen=True)
class SearchConfig:
    method: str = "ismcts"
    simulations: int = 32
    depth: int = 3
    candidates: int = 16
    exploration: float = 1.5
    particles: int = 32
    # Self-play only: Dirichlet(alpha) noise mixed into root priors with weight
    # `root_noise_fraction` (AlphaZero exploration). 0 disables (the default).
    root_noise_alpha: float = 0.0
    root_noise_fraction: float = 0.0
    # Simulator move generator: "fast" (cached, bit-identical output) or "reference".
    movegen: str = "fast"
    # Candidate shortlist: "score" keeps the top-scoring moves (original);
    # "mixed" keeps half by score and fills the rest by score + heuristic rack-leave
    # value, so leave-motivated plays and partial exchanges can be searched.
    shortlist: str = "score"
    # Root action selection: "puct" (AlphaZero visit counts; original) or
    # "gumbel" (Gumbel AlphaZero: Gumbel-top-k sampling + sequential halving,
    # policy target from completed Q-values; Danihelka et al., ICLR 2022).
    root_selection: str = "puct"
    gumbel_actions: int = 16          # m: actions considered at the root
    gumbel_c_visit: float = 50.0      # sigma(q) = (c_visit + max N) * c_scale * q01
    gumbel_c_scale: float = 1.0
    gumbel_scale: float = 1.0         # Gumbel noise scale; 0 = deterministic (evaluation)
    # root_selection "crn": the top crn_candidates moves by prior are each played
    # out on the SAME sampled worlds (opponent rack, bag order, draws), i.e.
    # common random numbers, simulations // crn_candidates samples each. After
    # the root move both sides play their argmax-policy move for crn_plies - 1
    # more plies, then the leaf is scored from the root player's view by the
    # value head ("value"), tanh(predicted final margin / 100) ("margin"),
    # tanh(spread / 100) ("spread"), or tanh((spread + rack-value difference)
    # / 100) with the heuristic leave formula ("equity"). Terminal leaves use
    # the actual result.
    crn_candidates: int = 6
    crn_leaf: str = "value"
    crn_plies: int = 2
    # root_selection "q" (no search): play argmax of
    # q_prior_weight * log prior + 100 * Q / q_temperature, Q from the network's Q
    # head (spread-to-go / 100); the policy target is the softmax of that score.
    q_prior_weight: float = 1.0
    q_temperature: float = 2.0       # points of Q per nat
    # q_objective "win" (needs model.win_head): rank by the win head's P(win)
    # instead of Q, converted to points near an even game: sigma(u) * sqrt(2 pi) *
    # (P - 1/2), with sigma(u) = q_sigma_a + q_sigma_b * u the spread uncertainty
    # at u unseen tiles (fitted on td4 self-play: 19.1 + 0.876 u); Q breaks ties
    # with weight q_win_tiebreak.
    q_objective: str = "spread"
    q_sigma_a: float = 19.1
    q_sigma_b: float = 0.876
    q_win_tiebreak: float = 0.1
    # q_leave_bonus > 0 (diagnostic): with >= 7 tiles in the bag, add
    # q_leave_bonus * Quackle's static leave value (equity - score, points) of each
    # candidate's kept tiles to its Q score in points.
    q_leave_bonus: float = 0.0
    # q_future_scale (spread objective, no search): rank moves by
    # score + q_future_scale * (100 * Q - score), i.e. scale the network's estimate of
    # what happens after the move (mostly leave value) relative to its points now.
    # 1.0 (default) is the plain Q pick.
    q_future_scale: float = 1.0
    # Late-game search (off by default). endgame_playout: with the bag empty the
    # position is exact (the opponent's rack is the unseen tiles), so every
    # candidate is played out to the end (at most endgame_plies plies) with both
    # sides playing the Q agent's move, and the best final spread is played.
    # endgame_replies > 0: after each candidate the opponent picks, among its
    # endgame_replies best replies by Q, the one worst for us (2-ply minimax, then
    # the playout). crn_bag: with root_selection "q", positions with
    # 1 <= bag <= crn_bag use the CRN search instead of the 1-ply Q choice.
    # crn_reply: CRN candidates and rollout replies chosen by the argmax "prior"
    # (original) or by the Q agent's score ("q").
    endgame_playout: bool = False
    endgame_replies: int = 0
    endgame_plies: int = 40
    crn_bag: int = 0
    crn_reply: str = "prior"
    # crn_shrink_tau > 0 (points; needs crn_leaf "qraw", i.e. leaves scored as
    # spread + 100 Q in points, not squashed): combine each candidate's simulated
    # value with the network's own estimate (Q at the root) instead of replacing it.
    # Per sample, values are centred across candidates (common luck removed); the
    # candidate's mean then updates a prior centred on its Q with sd tau, weighted
    # by the mean's standard error (Bayesian shrinkage). 0 = plain mean (original).
    crn_shrink_tau: float = 0.0
    # Advance all CRN rollouts together and batch each ply's network calls (same
    # results as one rollout at a time; needs Q-agent replies and a q/qraw leaf).
    crn_lockstep: bool = True
    # Exact one-tile-in-the-bag pre-endgame (Macondo's "1-PEG"): with one tile left,
    # every possible bag tile (weighted by how many are unseen) makes the rest a
    # perfect-information endgame. Each of the peg_candidates best candidates by the
    # Q agent's score is played on every such world; the opponent then picks its
    # worst-for-us reply among its peg_replies best by Q, and both sides play out by
    # the Q agent. Picks the highest win rate (ties: mean final spread).
    peg_one: bool = False
    peg_candidates: int = 10
    peg_replies: int = 4
    # peg_max_bag 2 extends it to two tiles in the bag: every possible pair (exact
    # hypergeometric weights) fixes the opponent's rack; which of two different
    # tiles is drawn first is averaged over two random draw orders (unbiased, not
    # enumerated: the Java engine shuffles the bag from a seed).
    peg_max_bag: int = 1
    # peg_sample_bag > peg_max_bag extends the solver to peg_max_bag < bag <=
    # peg_sample_bag by sampling: peg_samples bag contents (uniform splits of the
    # unseen tiles, which fixes the opponent's rack), the same samples and draw
    # orders for every candidate; play continues by the Q agent to the end.
    peg_sample_bag: int = 0
    # endgame_solver: with the bag empty (and inside the 1-tile pre-endgame, once our
    # move empties the bag) use the C++ alpha-beta endgame solver instead of the
    # Q-agent playouts: solver_width moves per node (all out-plays kept) plus the
    # pass, iterative deepening to solver_depth plies within solver_nodes nodes,
    # greedy play beyond the horizon.
    endgame_solver: bool = False
    solver_width: int = 12
    solver_depth: int = 6
    solver_nodes: int = 20000
    # cheaper solves inside the 1-tile pre-endgame (one per candidate per bag tile)
    peg_solver_width: int = 8
    peg_solver_depth: int = 4
    peg_solver_nodes: int = 3000
    peg_samples: int = 32
    # Opponent-rack inference: weight belief particles by "players keep good
    # tiles" (rackzero.belief.LeaveLikelihood) with this strength in 1/points;
    # 0 = every tile-consistent rack equally likely (the original).
    belief_beta: float = 0.0
    # pegsim_bag > 0: pre-endgame simulation to the end of the game (like Quackle's and
    # Macondo's simmers) for lo <= bag <= pegsim_bag, lo = 1, or peg_max_bag + 1 when
    # peg_one solves the smallest bags exactly. Sampled worlds (bag contents, which fix
    # the opponent's rack, and the draw order) are shared by every candidate (common
    # random numbers). Each of the pegsim_candidates best candidates by the Q agent's own
    # ranking is played; then both sides play the Q agent's move from their OWN
    # information (no clairvoyant worst-case reply), and once the bag is empty the C++
    # endgame solver finishes (pegsim_solver; else Q-agent play to the end).
    # Successive halving: every candidate gets pegsim_first worlds, then the better half
    # doubles its worlds, up to pegsim_samples. Rank: win rate + pegsim_spread_weight *
    # final spread, each shrunk toward the network's own estimate (win head, spread + Q)
    # with the weight of pegsim_prior worlds.
    pegsim_bag: int = 0
    pegsim_candidates: int = 12
    pegsim_first: int = 16
    pegsim_samples: int = 64
    pegsim_prior: float = 8.0
    pegsim_spread_weight: float = 0.0005
    pegsim_solver: bool = True
    # msim_lo > 0: mid-game simulation for msim_lo <= bag <= msim_hi (after the
    # pre-endgame searches above, which take precedence). Like Quackle's and MAGPIE's
    # simmers, but the leaf is scored by the network instead of a leave table. Each of
    # the msim_candidates best candidates by the Q agent's own ranking is played on
    # common sampled worlds (opponent rack from the root belief, same bag order for
    # every candidate); then msim_plies replies, each by the Q agent of whoever is to
    # move (from its own information), then the leaf, from the root player's view, in
    # points: "q" = spread + 100 * Q of the Q agent's move there (predicted final
    # spread), "margin" = the margin head's predicted final spread, "equity" = spread +
    # heuristic rack values (rack_value; a plain-simulation baseline), "spread" =
    # spread only. Terminal leaves use the final spread. Successive halving: every
    # candidate gets msim_first worlds, the better half doubles, up to msim_samples.
    # Rank: mean leaf value, shrunk toward the network's own estimate (spread + 100 Q)
    # with the weight of msim_prior worlds (q and margin leaves only).
    msim_lo: int = 0
    msim_hi: int = 100
    msim_candidates: int = 16
    msim_first: int = 16
    msim_samples: int = 128
    msim_plies: int = 2
    msim_leaf: str = "q"
    msim_prior: float = 0.0
    # csim_lo > 0: Corvid's own C++ simulation (rackzero.csim, the bridge's CSIM request) picks the
    # move for csim_lo <= bag <= csim_hi, from the full legal list: csim_candidates best by
    # score + Corvid leave (csim_leaves, x csim_scale), csim_iterations shared worlds each,
    # csim_plies replies by score + leave. Bridge: env RACKZERO_CSIM_BRIDGE.
    csim_lo: int = 0
    csim_hi: int = 100
    csim_iterations: int = 200
    csim_candidates: int = 12
    csim_plies: int = 2
    csim_scale: float = 1.5
    csim_leaves: str = "runs/leaves/CORVID50.csv"

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"Unknown search method {self.method!r}; choose from {METHODS}")
        if any(isinstance(n, bool) or not isinstance(n, int)
               for n in (self.simulations, self.depth, self.particles, self.candidates)):
            raise ValueError("Search budgets must be integers")
        if min(self.simulations, self.depth, self.particles) < 1 or self.candidates < 3:
            raise ValueError("Positive budgets and at least three candidates are required")
        if not math.isfinite(self.exploration) or self.exploration <= 0:
            raise ValueError("exploration must be finite and positive")
        for name in ("root_noise_alpha", "root_noise_fraction"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.root_noise_fraction > 1:
            raise ValueError("root_noise_fraction must be at most 1")
        if self.root_noise_fraction > 0 and self.root_noise_alpha <= 0:
            raise ValueError("root noise requires root_noise_alpha > 0")
        if self.movegen not in ("fast", "reference", "quackle"):
            raise ValueError("movegen must be fast, reference or quackle")
        if self.shortlist not in SHORTLISTS:
            raise ValueError(f"shortlist must be one of {SHORTLISTS}")
        if self.root_selection not in ROOT_SELECTIONS:
            raise ValueError(f"root_selection must be one of {ROOT_SELECTIONS}")
        if (isinstance(self.gumbel_actions, bool) or not isinstance(self.gumbel_actions, int)
                or self.gumbel_actions < 2):
            raise ValueError("gumbel_actions must be an integer >= 2")
        if (isinstance(self.crn_candidates, bool) or not isinstance(self.crn_candidates, int)
                or self.crn_candidates < 2):
            raise ValueError("crn_candidates must be an integer >= 2")
        if self.crn_leaf not in CRN_LEAVES:
            raise ValueError(f"crn_leaf must be one of {CRN_LEAVES}")
        if (isinstance(self.crn_plies, bool) or not isinstance(self.crn_plies, int)
                or self.crn_plies < 1):
            raise ValueError("crn_plies must be an integer >= 1")
        for name in ("q_prior_weight", "q_temperature", "q_leave_bonus", "q_future_scale"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.q_temperature <= 0:
            raise ValueError("q_temperature must be positive")
        for name, low in (("endgame_replies", 0), ("endgame_plies", 1), ("crn_bag", 0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < low:
                raise ValueError(f"{name} must be an integer >= {low}")
        if not isinstance(self.endgame_playout, bool):
            raise ValueError("endgame_playout must be true or false")
        if (isinstance(self.belief_beta, bool) or not isinstance(self.belief_beta, (int, float))
                or not math.isfinite(self.belief_beta) or self.belief_beta < 0):
            raise ValueError("belief_beta must be finite and nonnegative")
        if self.q_objective not in ("spread", "win"):
            raise ValueError("q_objective must be spread or win")
        for name in ("q_sigma_a", "q_sigma_b", "q_win_tiebreak"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        if (isinstance(self.crn_shrink_tau, bool) or not isinstance(self.crn_shrink_tau, (int, float))
                or not math.isfinite(self.crn_shrink_tau) or self.crn_shrink_tau < 0):
            raise ValueError("crn_shrink_tau must be finite and nonnegative")
        if not isinstance(self.endgame_solver, bool):
            raise ValueError("endgame_solver must be true or false")
        for name in ("solver_width", "solver_depth", "solver_nodes", "peg_solver_width",
                     "peg_solver_depth", "peg_solver_nodes"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if not isinstance(self.peg_one, bool):
            raise ValueError("peg_one must be true or false")
        for name, low in (("peg_candidates", 1), ("peg_replies", 1), ("peg_max_bag", 1),
                          ("peg_sample_bag", 0), ("peg_samples", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < low:
                raise ValueError(f"{name} must be an integer >= {low}")
        if not isinstance(self.crn_lockstep, bool):
            raise ValueError("crn_lockstep must be true or false")
        for name, low in (("pegsim_bag", 0), ("pegsim_candidates", 2), ("pegsim_first", 1),
                          ("pegsim_samples", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < low:
                raise ValueError(f"{name} must be an integer >= {low}")
        if self.pegsim_samples < self.pegsim_first:
            raise ValueError("pegsim_samples must be >= pegsim_first")
        for name in ("pegsim_prior", "pegsim_spread_weight"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        if not isinstance(self.pegsim_solver, bool):
            raise ValueError("pegsim_solver must be true or false")
        for name, low in (("msim_lo", 0), ("msim_hi", 0), ("msim_candidates", 2),
                          ("msim_first", 1), ("msim_samples", 1), ("msim_plies", 0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < low:
                raise ValueError(f"{name} must be an integer >= {low}")
        for name, low in (("csim_lo", 0), ("csim_hi", 0), ("csim_iterations", 1),
                          ("csim_candidates", 1), ("csim_plies", 0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < low:
                raise ValueError(f"{name} must be an integer >= {low}")
        if (isinstance(self.csim_scale, bool) or not isinstance(self.csim_scale, (int, float))
                or not math.isfinite(self.csim_scale) or self.csim_scale <= 0):
            raise ValueError("csim_scale must be finite and positive")
        if self.msim_samples < self.msim_first:
            raise ValueError("msim_samples must be >= msim_first")
        if self.msim_leaf not in ("q", "margin", "equity", "spread"):
            raise ValueError("msim_leaf must be q, margin, equity or spread")
        if (isinstance(self.msim_prior, bool) or not isinstance(self.msim_prior, (int, float))
                or not math.isfinite(self.msim_prior) or self.msim_prior < 0):
            raise ValueError("msim_prior must be finite and nonnegative")
        if self.crn_shrink_tau > 0 and self.crn_leaf not in ("qraw", "marginraw"):
            raise ValueError("crn_shrink_tau needs crn_leaf qraw or marginraw (leaves in points)")
        if self.crn_reply not in ("prior", "q"):
            raise ValueError("crn_reply must be prior or q")
        for name in ("gumbel_c_visit", "gumbel_c_scale", "gumbel_scale"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")


@dataclass
class SearchResult:
    moves: tuple[ScoredMove, ...]
    policy: np.ndarray            # training target: visit distribution, or Gumbel improved policy
    visits: np.ndarray
    value: float                  # mean backed-up root value (root player's view, [-1, 1])
    chance_outcomes: int = 0
    selected: int | None = None   # Gumbel root: the action to play (None for PUCT)
    q: np.ndarray | None = None   # root_selection "q": every candidate's Q (points / 100)
    win: np.ndarray | None = None  # P(mover wins) per candidate (win head or exact endgame)


def leave_values(observation: dict, moves: tuple[ScoredMove, ...]) -> np.ndarray:
    """The ``heuristic`` baseline's rack-leave term for every candidate (vectorized)."""
    rack = np.asarray(observation["rack"], dtype=np.int64)
    leaves = np.stack([rack - used_tiles(observation, m.move) for m in moves])
    vowels = leaves[:, [0, 4, 8, 14, 20]].sum(1)
    consonants = leaves[:, :26].sum(1) - vowels
    return (5 * leaves[:, 26] + 2 * leaves[:, 18] - 0.5 * (leaves @ POINTS)
            - np.abs(vowels - consonants) - np.maximum(leaves[:, :26] - 1, 0).sum(1))


def rack_value(rack: np.ndarray) -> float:
    """The heuristic leave formula (see ``leave_values``) applied to a whole rack."""
    rack = np.asarray(rack, dtype=np.int64)
    vowels = int(rack[[0, 4, 8, 14, 20]].sum())
    consonants = int(rack[:26].sum()) - vowels
    return float(5 * rack[26] + 2 * rack[18] - 0.5 * (rack @ POINTS)
                 - abs(vowels - consonants) - np.maximum(rack[:26] - 1, 0).sum())


def shortlist(moves: tuple[ScoredMove, ...], limit: int, observation: dict | None = None,
              mode: str = "score") -> tuple[ScoredMove, ...]:
    if len(moves) <= limit:
        return moves
    keep = sorted(range(len(moves)), key=lambda i: (-moves[i].score, i))[:limit]
    if mode == "mixed":
        if observation is None:
            raise ValueError("The mixed shortlist needs the acting player's observation")
        keep = keep[:limit // 2]
        equity = np.array([m.score for m in moves], dtype=np.float64) + leave_values(
            observation, moves)
        chosen = set(keep)
        for i in sorted(range(len(moves)), key=lambda i: (-equity[i], i)):
            if len(keep) >= limit:
                break
            if i not in chosen:
                keep.append(i)
                chosen.add(i)
    elif mode != "score":
        raise ValueError(f"Unknown shortlist mode {mode!r}")
    mandatory = [i for i, move in enumerate(moves) if move.move.kind == "pass"]
    exchanges = [i for i, move in enumerate(moves) if move.move.kind == "exchange"]
    if exchanges:
        mandatory.append(max(exchanges, key=lambda i: len(moves[i].move.exchange)))
    for index in mandatory:
        if index not in keep:
            replace = next(i for i in reversed(range(len(keep))) if keep[i] not in mandatory)
            keep[replace] = index
    return tuple(moves[i] for i in sorted(keep))


def enumerate_draws(pool: np.ndarray, count: int, max_outcomes: int = 1024):
    """Exact unordered chance outcomes for small pools; fail rather than silently prune."""
    if count < 0 or count > int(pool.sum()) or max_outcomes < 1:
        raise ValueError("Invalid chance enumeration budget or draw")
    active = np.flatnonzero(pool)
    outcomes = []

    def visit(index, remaining, draw):
        if len(outcomes) > max_outcomes:
            raise ValueError("Chance support exceeds max_outcomes; use sampling")
        if index == len(active):
            if remaining == 0:
                outcomes.append((draw.copy(), draw_probability(pool, draw)))
            return
        tile = active[index]
        for n in range(min(int(pool[tile]), remaining) + 1):
            draw[tile] = n
            visit(index + 1, remaining - n, draw)
        draw[tile] = 0

    visit(0, count, np.zeros(27, dtype=np.int64))
    if len(outcomes) > max_outcomes:
        raise ValueError("Chance support exceeds max_outcomes; use sampling")
    return outcomes


@dataclass
class ChanceNode:
    # Probabilities are conditional on a sampled world's bag, not a known live bag.
    outcomes: dict[tuple, tuple[int, float]] = field(default_factory=dict)

    def record(self, before: World, after: World, candidate: ScoredMove):
        player = before.observation["player"]
        spent = used_tiles(before.information().observation, candidate.move)
        draw = after.racks[player] - before.racks[player] + spent
        key = (tuple(before.bag), tuple(draw))
        visits, _ = self.outcomes.get(key, (0, 0.0))
        self.outcomes[key] = (visits + 1, draw_probability(before.bag, draw))


@dataclass
class Node:
    moves: tuple[ScoredMove, ...]
    priors: np.ndarray
    visits: np.ndarray
    totals: np.ndarray
    availability: np.ndarray
    chance: dict = field(default_factory=dict)
    rack_sum: np.ndarray = field(default_factory=lambda: np.zeros(27))
    particles: int = 0
    noise: np.ndarray | None = None


def information_key(info: InformationState):
    obs = info.observation
    return (obs["board"].tobytes(), obs["board_blanks"].tobytes(),
            obs["rack"].tobytes(), tuple(obs["scores"]), obs["player"],
            obs["bag_size"], obs["opponent_rack_size"], obs["scoreless_turns"],
            obs["turn"], info.history)


_CSIM_ENGINES: dict = {}


class Search:
    """Bounded comparisons, not a claim to solve imperfect-information Scrabble.

    ISMCTS/belief optimize only root-player decisions; opponent actions follow
    an observation-only policy. Determinization variants deliberately retain
    perfect-information continuation bias as experimental baselines.
    """

    def __init__(self, simulator: Simulator, model, config: SearchConfig,
                 rng: np.random.Generator):
        self.simulator, self.model, self.config, self.rng = simulator, model, config, rng
        self.nodes: dict[tuple, Node] = {}
        self._root_noise: np.ndarray | None = None

    def _prediction(self, info, moves, mean=None):
        if self.model is not None and self.config.method != "pimc":
            return self.model.predict(info, moves, mean)[:2]
        scores = np.array([m.score for m in moves], dtype=np.float64) / 10
        probs = np.exp(scores - scores.max())
        probs /= probs.sum()
        obs = info.observation
        player = obs["player"]
        value = float(np.tanh((obs["scores"][player] - obs["scores"][1 - player]) / 100))
        return probs, value

    def _node(self, key, info, moves, mean=None):
        if key not in self.nodes:
            priors, _ = self._prediction(info, moves, mean)
            priors = np.asarray(priors, dtype=np.float64)
            if (priors.shape != (len(moves),) or np.any(priors < 0)
                    or not np.all(np.isfinite(priors)) or priors.sum() <= 0):
                raise ValueError("Policy returned invalid candidate probabilities")
            self.nodes[key] = Node(moves, priors / priors.sum(), np.zeros(len(moves), dtype=np.int64),
                                   np.zeros(len(moves)), np.zeros(len(moves), dtype=np.int64))
            if key[0] == "root" and self._root_noise is not None:
                self.nodes[key].noise = self._root_noise
        return self.nodes[key]

    def _select(self, node: Node) -> int:
        node.availability += 1
        q = node.totals / np.maximum(1, node.visits)
        priors = node.priors
        if node.noise is not None:
            fraction = self.config.root_noise_fraction
            priors = (1 - fraction) * priors + fraction * node.noise
        bonus = (self.config.exploration * priors
                 * np.sqrt(node.availability) / (1 + node.visits))
        return int(np.argmax(q + bonus))

    def _terminal(self, world, root):
        scores = world.observation["scores"]
        return float(np.sign(scores[root] - scores[1 - root]))

    def _leaf_value(self, world, info):
        if self.model is not None and self.config.method != "pimc":
            if hasattr(self.model, "predict_value"):
                return self.model.predict_value(info)[0]
            moves = self._legal_shortlist(world, self.rng, info)
            return self._prediction(info, moves)[1]
        obs = info.observation
        player = obs["player"]
        return float(np.tanh((obs["scores"][player] - obs["scores"][1 - player]) / 100))

    def _shortlist(self, moves, info):
        return shortlist(moves, self.config.candidates, info.observation, self.config.shortlist)

    def _legal_shortlist(self, world, rng, info):
        """Shortlisted legal moves of a sampled world (``info`` is its observer's view)."""
        if hasattr(self.simulator, "shortlisted_moves"):
            return self.simulator.shortlisted_moves(world, rng, self.config.candidates,
                                                    self.config.shortlist)
        return self._shortlist(self.simulator.legal_moves(world, rng), info)

    def _simulate(self, world, root, depth, root_moves, root_mean, tree_id=None, forced=None):
        if world.terminal:
            return self._terminal(world, root)
        info = world.information()
        player = info.observation["player"]
        if depth >= self.config.depth:
            value = self._leaf_value(world, info)
            return value if player == root else -value
        moves = (root_moves if depth == 0 else
                 self._legal_shortlist(world, self.rng, info))
        info_methods = self.config.method in ("ismcts", "belief")
        if info_methods and player != root:
            # Opponent cannot choose with knowledge of the root player's private rack.
            priors, _ = self._prediction(info, moves)
            index = int(self.rng.choice(len(moves), p=np.asarray(priors) / np.sum(priors)))
            after = self.simulator.step(world, moves[index].move, self.rng)
            return self._simulate(after, root, depth + 1, root_moves, root_mean, tree_id)
        key = ("root", tree_id) if depth == 0 else information_key(info)
        if not info_methods and depth > 0:
            key = (key, tuple(world.racks[1 - player]), tuple(world.bag), tree_id)
        node = self._node(key, info, moves, root_mean if depth == 0 else None)
        if self.config.method == "belief":
            node.rack_sum += world.racks[1 - player]
            node.particles += 1
            # Particle means are simulator estimates, never the actual live hidden rack.
            priors, _ = self._prediction(
                info, node.moves, root_mean if depth == 0 else node.rack_sum / node.particles)
            node.priors = np.asarray(priors, dtype=np.float64)
        index = forced if depth == 0 and forced is not None else self._select(node)
        candidate = node.moves[index]
        after = self.simulator.step(world, candidate.move, self.rng)
        node.chance.setdefault(index, ChanceNode()).record(world, after, candidate)
        value = self._simulate(after, root, depth + 1, root_moves, root_mean, tree_id)
        node.visits[index] += 1
        node.totals[index] += value if player == root else -value
        return value

    def _belief_input(self, info: InformationState, belief: RackBelief):
        """Root belief features: rich posterior summary when the model accepts it."""
        if self.model is not None and hasattr(self.model, "belief_features"):
            return self.model.belief_features(info, belief)
        return belief.expected()

    def _root_stats(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        roots = [node for key, node in self.nodes.items()
                 if len(key) == 2 and key[0] == "root"]
        visits = sum((node.visits for node in roots), np.zeros(count, dtype=np.int64))
        totals = sum((node.totals for node in roots), np.zeros(count))
        return visits, totals

    def _sigma(self, q: np.ndarray, visits: np.ndarray) -> np.ndarray:
        """Gumbel AlphaZero's monotone transform of values in [-1, 1] (rescaled to [0, 1])."""
        c = self.config
        return (c.gumbel_c_visit + float(visits.max())) * c.gumbel_c_scale * (q + 1) / 2

    def _gumbel(self, moves, prior, prior_value, simulate):
        """Gumbel-top-k root sampling with sequential halving over ``simulations``.

        Returns (improved policy over all candidates, selected index).
        """
        c = self.config
        count = len(moves)
        logits = np.log(np.maximum(prior, 1e-12))
        gumbel = (self.rng.gumbel(size=count) * c.gumbel_scale if c.gumbel_scale > 0
                  else np.zeros(count))
        m = min(c.gumbel_actions, count, c.simulations)
        remaining = list(np.argsort(-(gumbel + logits), kind="stable")[:m])
        phases = max(1, math.ceil(math.log2(m))) if m > 1 else 1
        used = 0

        def score(actions):
            visits, totals = self._root_stats(count)
            q = totals / np.maximum(1, visits)
            values = gumbel + logits + self._sigma(q, visits)
            return [values[a] for a in actions]

        for phase in range(phases):
            per_action = max(1, c.simulations // (phases * len(remaining)))
            for _ in range(per_action):
                for action in remaining:
                    if used < c.simulations:
                        simulate(used, int(action))
                        used += 1
            if len(remaining) > 1 and phase < phases - 1:
                order = np.argsort(-np.array(score(remaining)), kind="stable")
                remaining = [remaining[i] for i in order[:math.ceil(len(remaining) / 2)]]
        while used < c.simulations:   # rounding leftovers go to the surviving actions
            for action in remaining:
                if used < c.simulations:
                    simulate(used, int(action))
                    used += 1
        selected = int(remaining[int(np.argmax(score(remaining)))])
        visits, totals = self._root_stats(count)
        visited = visits > 0
        q = np.where(visited, totals / np.maximum(1, visits), 0.0)
        # Completed Q: unvisited actions get v_mix, the prior-weighted mix of the
        # network value and the visited actions' values.
        mass = float(prior[visited].sum())
        n = float(visits.sum())
        v_mix = prior_value if mass <= 0 else (
            (prior_value + n * float((prior[visited] * q[visited]).sum()) / mass) / (1 + n))
        completed = np.where(visited, q, v_mix)
        z = logits + self._sigma(completed, visits)
        improved = np.exp(z - z.max())
        return improved / improved.sum(), selected

    def _crn_leaf(self, world: World, root: int) -> float:
        leaf = self.config.crn_leaf
        if world.terminal:
            if leaf in ("qraw", "marginraw"):   # leaves in points / 100: the final spread, not +-1
                scores = world.observation["scores"]
                return float(scores[root] - scores[1 - root]) / 100
            return self._terminal(world, root)
        if leaf in ("spread", "equity"):
            scores = world.observation["scores"]
            spread = float(scores[root] - scores[1 - root])
            if leaf == "equity":
                spread += rack_value(world.racks[root]) - rack_value(world.racks[1 - root])
            return math.tanh(spread / 100)
        info = world.information()
        if leaf in ("q", "qraw"):
            # Spread now plus the Q head's spread-to-go for the move the Q agent
            # would play here (leaf player's view); "qraw" keeps it in points / 100.
            obs = info.observation
            player = int(obs["player"])
            moves = self._legal_shortlist(world, self.rng, info)
            score, q = self._q_pick(info, moves)
            spread = float(obs["scores"][player] - obs["scores"][1 - player])
            value = (spread + 100 * float(q[int(np.argmax(score))])) / 100
            if leaf == "q":
                value = math.tanh(value)
            return value if player == root else -value
        if leaf == "marginraw":
            # The margin head's predicted final margin (points / 100): no maximum over
            # noisy move values, so no optimistic bias toward positions with many options.
            value = self.model.predict_value(info)[1] / 100
            return value if info.observation["player"] == root else -value
        if leaf == "margin" and hasattr(self.model, "predict_value"):
            value = math.tanh(self.model.predict_value(info)[1] / 100)
        else:
            value = self._leaf_value(world, info)
        return value if info.observation["player"] == root else -value

    def _q_pick(self, info, moves, mean=None):
        """The Q agent's score per candidate (q_prior_weight * log prior + 100 Q /
        q_temperature) and Q (points / 100)."""
        prior, q = self.model.predict_q(info, moves, mean)
        q = np.asarray(q, dtype=np.float64)
        c = self.config
        score = (c.q_prior_weight * np.log(np.maximum(np.asarray(prior, dtype=np.float64), 1e-12))
                 + 100 * q / c.q_temperature)
        return score, q

    def _reply(self, info, replies) -> int:
        if self.config.crn_reply == "q":
            return int(np.argmax(self._q_pick(info, replies)[0]))
        priors, _ = self._prediction(info, replies)
        return int(np.argmax(priors))

    def _playout(self, world: World, root: int, rng) -> float:
        """Both sides play the Q agent's move to the end; final spread for root."""
        for _ in range(self.config.endgame_plies):
            if world.terminal:
                break
            info = world.information()
            replies = self._legal_shortlist(world, rng, info)
            world = self.simulator.step(world, replies[int(np.argmax(
                self._q_pick(info, replies)[0]))].move, rng)
        scores = world.observation["scores"]
        return float(scores[root] - scores[1 - root])

    def _peg_lockstep(self, info, moves, root, candidates, worlds) -> np.ndarray:
        """Final spreads [world, candidate] of the pre-endgame rollouts (root move, the
        opponent's worst-for-us of its peg_replies best replies, then the Q agent for
        both sides to the end), all advanced together with batched network calls.
        ``worlds``: (opponent rack counts, seed) pairs, shared by every candidate."""
        import copy
        c = self.config

        def scores(states):
            infos = [st.information() for st in states]
            lists = [self._legal_shortlist(st, r, inf) for st, r, inf in
                     zip(states, [rngs[k] for k in keys], infos)]
            out = []
            for (prior, q), replies in zip(self.model.predict_q_many(list(zip(infos, lists))), lists):
                q = np.asarray(q, dtype=np.float64)
                out.append((replies, c.q_prior_weight * np.log(np.maximum(
                    np.asarray(prior, dtype=np.float64), 1e-12)) + 100 * q / c.q_temperature))
            return out

        state, rngs = {}, {}
        for w, (opp, seed) in enumerate(worlds):
            world = self.simulator.determinize(info, opp)
            for col, i in enumerate(candidates):
                rng = np.random.default_rng(seed)
                state[(w, col, -1)] = self.simulator.step(world, moves[i].move, rng)
                rngs[(w, col, -1)] = rng
        keys = [k for k, st in state.items() if not st.terminal]
        if keys:
            for key, (replies, score) in zip(keys, scores([state[k] for k in keys])):
                w, col, _ = key
                for r, j in enumerate(np.argsort(-score, kind="stable")[:c.peg_replies]):
                    rng = copy.deepcopy(rngs[key])
                    state[(w, col, r)] = self.simulator.step(state[key], replies[j].move, rng)
                    rngs[(w, col, r)] = rng
                del state[key], rngs[key]
        for _ in range(c.endgame_plies):
            keys = [k for k, st in state.items() if not st.terminal]
            if not keys:
                break
            for key, (replies, score) in zip(keys, scores([state[k] for k in keys])):
                state[key] = self.simulator.step(state[key], replies[int(np.argmax(score))].move,
                                                 rngs[key])
        out = np.full((len(worlds), len(candidates)), np.inf)
        for (w, col, _), st in state.items():
            sc = st.observation["scores"]
            out[w, col] = min(out[w, col], float(sc[root] - sc[1 - root]))
        return out

    def _peg_one(self, info, moves, mean, root) -> SearchResult:
        """One tile in the bag: average every candidate's exact endgame outcome over
        the possible last tiles (see SearchConfig.peg_one)."""
        from rackzero.game import DISTRIBUTION, board_counts
        c = self.config
        obs = info.observation
        unseen = DISTRIBUTION - board_counts(obs) - np.asarray(obs["rack"], dtype=np.int64)
        score, root_q = self._q_pick(info, moves, mean)
        candidates = np.argsort(-score, kind="stable")[:min(c.peg_candidates, len(moves))]
        spread = float(obs["scores"][root] - obs["scores"][1 - root])
        from itertools import combinations_with_replacement
        from math import comb
        size = int(obs["bag_size"])
        types = np.flatnonzero(unseen)
        total = comb(int(unseen.sum()), size)
        worlds = []   # (bag counts, probability, draw-order seeds)
        if size > c.peg_max_bag:   # sampled: common bag contents and draw orders
            pool = np.repeat(np.arange(27), unseen)
            sampler = np.random.default_rng(int(self.rng.integers(0, 2**63 - 1)))
            for k in range(c.peg_samples):
                bag = np.bincount(sampler.permutation(pool)[:size], minlength=27)
                worlds.append((bag, 1.0 / c.peg_samples, (int(sampler.integers(0, 2**31)),)))
        for chosen in (() if size > c.peg_max_bag
                       else combinations_with_replacement(types.tolist(), size)):
            bag = np.bincount(chosen, minlength=27)
            if np.any(bag > unseen):
                continue
            weight = float(np.prod([comb(int(unseen[t]), int(bag[t])) for t in set(chosen)])) / total
            worlds.append((bag, weight, (0,) if len(set(chosen)) == 1 else (0, 1)))
        tiles = np.flatnonzero(unseen)   # number of bag worlds, reported as visits
        win = np.zeros(len(moves))
        finals = np.zeros(len(moves))
        if size > c.peg_max_bag:   # sampled: every rollout advanced together, batched
            outcome = self._peg_lockstep(info, moves, root, candidates,
                                         [(unseen - bag, seeds[0]) for bag, _, seeds in worlds])
            for col, i in enumerate(candidates):
                finals[i] = outcome[:, col].mean()
                win[i] = ((outcome[:, col] > 0) + 0.5 * (outcome[:, col] == 0)).mean()
        for i in (candidates if size <= c.peg_max_bag else ()):
            for bag, weight, seeds in worlds:
                world = self.simulator.determinize(info, unseen - bag)
                for seed in seeds:   # two random draw orders of two different tiles
                    rng = np.random.default_rng(seed)
                    after = self.simulator.step(world, moves[i].move, rng)
                    if after.terminal:
                        final = self._playout(after, root, rng)
                    elif c.endgame_solver and int(after.observation["bag_size"]) == 0:
                        value, _, _, _ = self.simulator.solve_endgame(
                            after, c.peg_solver_width, c.peg_solver_depth, c.peg_solver_nodes)
                        sc = after.observation["scores"]
                        final = float(sc[root] - sc[1 - root]) - value
                    else:
                        reply_info = after.information()
                        replies = self._legal_shortlist(after, rng, reply_info)
                        reply_score, _ = self._q_pick(reply_info, replies)
                        top = np.argsort(-reply_score, kind="stable")[:c.peg_replies]
                        final = min(self._playout(self.simulator.step(after, replies[j].move, rng),
                                                  root, rng) for j in top)
                    share = weight / len(seeds)
                    finals[i] += share * final
                    win[i] += share * ((final > 0) + 0.5 * (final == 0))
        tiles = worlds
        rank = np.full(len(moves), -np.inf)
        rank[candidates] = win[candidates] * 1e4 + finals[candidates]
        selected = int(np.argmax(rank))
        q = np.asarray(root_q, dtype=np.float64).copy()
        q[candidates] = (finals[candidates] - spread) / 100
        z = np.where(np.isfinite(rank), (100 * q) / c.q_temperature, -np.inf)
        policy = np.exp(z - z[np.isfinite(z)].max())
        visits = np.zeros(len(moves), dtype=np.int64)
        visits[candidates] = len(tiles)
        win_out = np.full(len(moves), np.nan)
        win_out[candidates] = win[candidates]
        return SearchResult(moves, policy / policy.sum(), visits,
                            float(np.clip(q[selected], -1, 1)), 0, selected, q,
                            np.where(np.isnan(win_out), 0.0, win_out))

    def _pegsim_rollouts(self, info, moves, root, jobs, worlds, cache) -> dict:
        """Final spreads for ``root`` of the (world, candidate) ``jobs``: the candidate,
        then the Q agent for whoever is to move (from that player's own information)
        until the bag is empty, then the endgame solver (see SearchConfig.pegsim_bag).
        All rollouts advance together with one batched network call per ply."""
        c = self.config
        state, rngs, out = {}, {}, {}
        for w, i in jobs:
            opp, seed = worlds[w]
            if w not in cache:
                cache[w] = self.simulator.determinize(info, opp)
            rngs[(w, i)] = np.random.default_rng(seed)
            state[(w, i)] = self.simulator.step(cache[w], moves[i].move, rngs[(w, i)])

        def final(st):
            sc = st.observation["scores"]
            return float(sc[root] - sc[1 - root])

        for _ in range(c.endgame_plies + 1):
            pending = []
            for key, st in state.items():
                if key in out:
                    continue
                obs = st.observation
                if st.terminal:
                    out[key] = final(st)
                elif c.pegsim_solver and int(obs["bag_size"]) == 0:
                    value, _, _, _ = self.simulator.solve_endgame(
                        st, c.peg_solver_width, c.peg_solver_depth, c.peg_solver_nodes)
                    mover = int(obs["player"])
                    end = float(obs["scores"][mover] - obs["scores"][1 - mover]) + float(value)
                    out[key] = end if mover == root else -end
                else:
                    pending.append(key)
            if not pending:
                break
            infos = [state[k].information() for k in pending]
            lists = [self._legal_shortlist(state[k], rngs[k], inf) for k, inf in zip(pending, infos)]
            for key, replies, (prior, q) in zip(
                    pending, lists, self.model.predict_q_many(list(zip(infos, lists)))):
                score = (c.q_prior_weight * np.log(np.maximum(np.asarray(prior, dtype=np.float64), 1e-12))
                         + 100 * np.asarray(q, dtype=np.float64) / c.q_temperature)
                state[key] = self.simulator.step(state[key], replies[int(np.argmax(score))].move,
                                                 rngs[key])
        for key, st in state.items():   # ply limit reached
            out.setdefault(key, final(st))
        return out

    def _pegsim(self, info, moves, mean, root) -> SearchResult:
        """Pre-endgame simulation to the end of the game (see SearchConfig.pegsim_bag)."""
        from rackzero.game import DISTRIBUTION, board_counts
        c = self.config
        obs = info.observation
        unseen = DISTRIBUTION - board_counts(obs) - np.asarray(obs["rack"], dtype=np.int64)
        size = int(obs["bag_size"])
        base = self._q_root(moves, info, mean)   # the Q agent's own ranking and estimates
        spread = float(obs["scores"][root] - obs["scores"][1 - root])
        f_net = spread + 100 * np.asarray(base.q, dtype=np.float64)
        p_net = None if base.win is None else np.asarray(base.win, dtype=np.float64)
        candidates = [int(i) for i in np.argsort(-base.policy, kind="stable")[
            :min(c.pegsim_candidates, len(moves))]]
        sampler = np.random.default_rng(int(self.rng.integers(0, 2**63 - 1)))
        pool = np.repeat(np.arange(27), unseen)
        worlds, cache = [], {}
        finals = {i: [] for i in candidates}

        def estimate(i):
            fin = np.asarray(finals[i], dtype=np.float64)
            n, n0 = len(fin), c.pegsim_prior
            won = float(((fin > 0) + 0.5 * (fin == 0)).sum())
            w_hat = won / n if p_net is None else (n0 * p_net[i] + won) / (n0 + n)
            s_hat = (n0 * f_net[i] + float(fin.sum())) / (n0 + n)
            return w_hat, s_hat

        def rank(i):
            w_hat, s_hat = estimate(i)
            return w_hat + c.pegsim_spread_weight * s_hat

        active, n = list(candidates), c.pegsim_first
        while True:
            while len(worlds) < n:
                bag = np.bincount(sampler.permutation(pool)[:size], minlength=27)
                worlds.append((unseen - bag, int(sampler.integers(0, 2**63 - 1))))
            jobs = [(w, i) for i in active for w in range(len(finals[i]), n)]
            result = self._pegsim_rollouts(info, moves, root, jobs, worlds, cache)
            for w, i in jobs:
                finals[i].append(result[(w, i)])
            if n >= c.pegsim_samples:
                break
            active = sorted(active, key=rank, reverse=True)[:max(2, (len(active) + 1) // 2)]
            n = min(2 * n, c.pegsim_samples)
        selected = max(active, key=rank)
        q = np.asarray(base.q, dtype=np.float64).copy()
        win = (np.zeros(len(moves)) if p_net is None else p_net.copy())
        visits = np.zeros(len(moves), dtype=np.int64)
        for i in candidates:
            w_hat, s_hat = estimate(i)
            q[i], win[i], visits[i] = (s_hat - spread) / 100, w_hat, len(finals[i])
        z = 100 * q / c.q_temperature
        policy = np.exp(z - z.max())
        return SearchResult(moves, policy / policy.sum(), visits,
                            float(np.clip(q[selected], -1, 1)), 0, selected, q, win)

    def _msim_rollouts(self, info, moves, root, jobs, worlds, cache) -> dict:
        """Leaf values (points, root's view) of the (world, candidate) ``jobs``: the
        candidate, msim_plies Q-agent replies, then the leaf (see SearchConfig.msim_lo).
        All rollouts advance together with one batched network call per ply."""
        c = self.config
        state, rngs, out = {}, {}, {}
        for w, i in jobs:
            opp, seed = worlds[w]
            if w not in cache:
                cache[w] = self.simulator.determinize(info, opp)
            rngs[(w, i)] = np.random.default_rng(seed)
            state[(w, i)] = self.simulator.step(cache[w], moves[i].move, rngs[(w, i)])

        def spread_of(st, player):
            sc = st.observation["scores"]
            return float(sc[player] - sc[1 - player])

        def q_batch(keys):
            infos = [state[k].information() for k in keys]
            lists = [self._legal_shortlist(state[k], rngs[k], inf) for k, inf in zip(keys, infos)]
            outs = self.model.predict_q_many(list(zip(infos, lists)))
            picks = []
            for (prior, q) in outs:
                q = np.asarray(q, dtype=np.float64)
                score = (c.q_prior_weight * np.log(np.maximum(np.asarray(prior, dtype=np.float64), 1e-12))
                         + 100 * q / c.q_temperature)
                best = int(np.argmax(score))
                picks.append((best, float(q[best])))
            return infos, lists, picks

        for _ in range(c.msim_plies):
            pending = [k for k, st in state.items() if not st.terminal]
            if not pending:
                break
            _, lists, picks = q_batch(pending)
            for key, replies, (best, _) in zip(pending, lists, picks):
                state[key] = self.simulator.step(state[key], replies[best].move, rngs[key])
        pending = []
        for key, st in state.items():
            if st.terminal:
                out[key] = spread_of(st, root)
            else:
                pending.append(key)
        if not pending:
            return out
        if c.msim_leaf == "q":
            infos, _, picks = q_batch(pending)
            for key, inf, (_, qbest) in zip(pending, infos, picks):
                mover = int(inf.observation["player"])
                value = spread_of(state[key], mover) + 100 * qbest
                out[key] = value if mover == root else -value
        elif c.msim_leaf == "margin":
            infos = [state[k].information() for k in pending]
            for key, inf, margin in zip(pending, infos, self.model.predict_margin_many(infos)):
                mover = int(inf.observation["player"])
                out[key] = float(margin) if mover == root else -float(margin)
        else:
            for key in pending:
                value = spread_of(state[key], root)
                if c.msim_leaf == "equity":
                    racks = state[key].racks
                    value += rack_value(racks[root]) - rack_value(racks[1 - root])
                out[key] = value
        return out

    def _msim(self, info, moves, mean, belief, root) -> SearchResult:
        """Mid-game simulation with network-scored leaves (see SearchConfig.msim_lo)."""
        c = self.config
        obs = info.observation
        base = self._q_root(moves, info, mean)   # the Q agent's own ranking and estimates
        spread = float(obs["scores"][root] - obs["scores"][1 - root])
        f_net = spread + 100 * np.asarray(base.q, dtype=np.float64)
        candidates = [int(i) for i in np.argsort(-base.policy, kind="stable")[
            :min(c.msim_candidates, len(moves))]]
        sampler = np.random.default_rng(int(self.rng.integers(0, 2**63 - 1)))
        n0 = c.msim_prior if c.msim_leaf in ("q", "margin") else 0.0
        worlds, cache = [], {}
        values = {i: [] for i in candidates}

        def estimate(i):
            v = np.asarray(values[i], dtype=np.float64)
            return (n0 * f_net[i] + float(v.sum())) / (n0 + len(v))

        active, n = list(candidates), c.msim_first
        while True:
            while len(worlds) < n:
                worlds.append((belief.sample(), int(sampler.integers(0, 2**63 - 1))))
            jobs = [(w, i) for i in active for w in range(len(values[i]), n)]
            result = self._msim_rollouts(info, moves, root, jobs, worlds, cache)
            for w, i in jobs:
                values[i].append(result[(w, i)])
            if n >= c.msim_samples or len(active) <= 1:
                break
            active = sorted(active, key=estimate, reverse=True)[:max(2, (len(active) + 1) // 2)]
            n = min(2 * n, c.msim_samples)
        selected = max(active, key=estimate)
        q = np.asarray(base.q, dtype=np.float64).copy()
        visits = np.zeros(len(moves), dtype=np.int64)
        if c.msim_leaf in ("q", "margin"):
            for i in candidates:
                q[i] = (estimate(i) - spread) / 100
        for i in candidates:
            visits[i] = len(values[i])
        policy = np.zeros(len(moves))
        policy[selected] = 1.0
        return SearchResult(moves, policy, visits, float(np.clip(q[selected], -1, 1)), 0,
                            selected, q, base.win)

    def _csim(self, info, legal, moves, mean) -> SearchResult:
        """Corvid's own simulation picks the move to play from the full legal list (see
        SearchConfig.csim_lo). Training variant: the leave table is reloaded whenever its
        file changes (refreshed from the current network between iterations); the pick
        replaces the last shortlist entry if missing (records hold search.candidates
        moves); the policy stays the Q softmax, so exploration and the policy target are
        as without CSIM and only the played move changes."""
        c = self.config
        stamp = os.stat(c.csim_leaves).st_mtime_ns
        key = (c.csim_leaves, stamp, c.csim_scale, c.csim_candidates, c.csim_plies, c.csim_iterations)
        engine = _CSIM_ENGINES.get(key)
        if engine is None:   # one bridge per worker process; restarted when the leaves change
            for old in [k for k in _CSIM_ENGINES if k[0] == c.csim_leaves]:
                _CSIM_ENGINES.pop(old).close()
            from rackzero.csim import CorvidSim
            engine = _CSIM_ENGINES[key] = CorvidSim(
                self.simulator._template.words, c.csim_leaves, c.csim_scale,
                candidates=c.csim_candidates, plies=c.csim_plies, iterations=c.csim_iterations)
        engine.rng = np.random.default_rng(int(self.rng.integers(0, 2**62)))
        pick = legal[engine.choose(info.observation, legal)]
        moves = tuple(moves)
        if pick not in moves:
            moves = (moves[:-1] if len(moves) >= c.candidates else moves) + (pick,)
        selected = moves.index(pick)
        base = self._q_root(moves, info, mean)
        q = None if base.q is None else np.asarray(base.q, dtype=np.float64)
        value = float(np.clip(q[selected], -1, 1)) if q is not None else base.value
        return SearchResult(moves, base.policy, np.zeros(len(moves), dtype=np.int64), value, 0,
                            selected, base.q, base.win)

    def _endgame(self, info, moves, belief, root) -> SearchResult:
        """Bag empty: exact world; every candidate is played out (optionally after
        the opponent's worst-for-us reply among its endgame_replies best by Q)."""
        c = self.config
        world = self.simulator.determinize(info, belief.sample())
        obs = info.observation
        spread = float(obs["scores"][root] - obs["scores"][1 - root])
        if c.endgame_solver:
            value, best, _, _ = self.simulator.solve_endgame(world, c.solver_width, c.solver_depth,
                                                          c.solver_nodes)
            found = [i for i, m in enumerate(moves) if m.move == best]
            if found:
                selected = found[0]
            else:
                moves = tuple(moves) + (ScoredMove(best, 0),)
                selected = len(moves) - 1
            _, root_q = self._q_pick(info, moves)
            q = np.asarray(root_q, dtype=np.float64).copy()
            q[selected] = value / 100
            policy = np.zeros(len(moves))
            policy[selected] = 1.0
            win = np.full(len(moves), 0.0)
            win[selected] = float(spread + value > 0) + 0.5 * float(spread + value == 0)
            return SearchResult(moves, policy, np.ones(len(moves), dtype=np.int64),
                                float(np.clip(value / 100, -1, 1)), 0, selected, q, win)
        finals = np.empty(len(moves))
        rng = np.random.default_rng(0)   # nothing is drawn with the bag empty
        for i, move in enumerate(moves):
            after = self.simulator.step(world, move.move, rng)
            if c.endgame_replies and not after.terminal:
                reply_info = after.information()
                replies = self._legal_shortlist(after, rng, reply_info)
                score, _ = self._q_pick(reply_info, replies)
                top = np.argsort(-score, kind="stable")[:c.endgame_replies]
                finals[i] = min(self._playout(self.simulator.step(after, replies[j].move, rng),
                                              root, rng) for j in top)
            else:
                finals[i] = self._playout(after, root, rng)
        q = (finals - spread) / 100
        selected = int(np.argmax(finals))
        z = 100 * q / c.q_temperature
        policy = np.exp(z - z.max())
        win = (finals > 0) + 0.5 * (finals == 0)
        return SearchResult(moves, policy / policy.sum(), np.ones(len(moves), dtype=np.int64),
                            float(np.clip(q[selected], -1, 1)), 0, selected, q, win)

    def _crn_rollout(self, world: World, root: int, move, seed: int) -> float:
        """Root move, then crn_plies - 1 argmax-policy plies, then the leaf.
        The same ``seed`` for every candidate gives every candidate the same bag
        order (Java shuffles with a seed drawn from this generator)."""
        rng = np.random.default_rng(seed)
        world = self.simulator.step(world, move.move, rng)
        for _ in range(self.config.crn_plies - 1):
            if world.terminal:
                break
            info = world.information()
            replies = self._legal_shortlist(world, rng, info)
            world = self.simulator.step(world, replies[self._reply(info, replies)].move, rng)
        return self._crn_leaf(world, root)

    def _lockstep_values(self, worlds, root, candidates, moves, seeds) -> np.ndarray:
        """All (sample, candidate) rollouts of ``_crn_rollout`` advanced together, with
        each ply's network calls batched; Q-agent replies and a q/qraw leaf only.
        Same values as the sequential rollouts (same seeds, same moves)."""
        c = self.config
        jobs = [(s, j) for s in range(len(worlds)) for j in range(len(candidates))]
        rngs = {job: np.random.default_rng(seeds[job[0]]) for job in jobs}
        state = {(s, j): self.simulator.step(worlds[s], moves[candidates[j]].move, rngs[(s, j)])
                 for s, j in jobs}

        def batch(active):
            infos = [state[job].information() for job in active]
            lists = [self._legal_shortlist(state[job], rngs[job], info)
                     for job, info in zip(active, infos)]
            return infos, lists, self.model.predict_q_many(list(zip(infos, lists)))

        for _ in range(c.crn_plies - 1):
            active = [job for job in jobs if not state[job].terminal]
            if not active:
                break
            _, lists, outputs = batch(active)
            for job, replies, (prior, q) in zip(active, lists, outputs):
                q = np.asarray(q, dtype=np.float64)
                score = (c.q_prior_weight * np.log(np.maximum(np.asarray(prior, dtype=np.float64), 1e-12))
                         + 100 * q / c.q_temperature)
                state[job] = self.simulator.step(state[job], replies[int(np.argmax(score))].move, rngs[job])
        values = np.zeros((len(worlds), len(candidates)))
        active = [job for job in jobs if not state[job].terminal]
        for job in jobs:
            if state[job].terminal:
                values[job] = self._crn_leaf(state[job], root)
        if active and c.crn_leaf == "marginraw":
            infos = [state[job].information() for job in active]
            for job, info, margin in zip(active, infos, self.model.predict_margin_many(infos)):
                value = margin / 100
                values[job] = value if int(info.observation["player"]) == root else -value
            return values
        if active:
            infos, _, outputs = batch(active)
            for job, info, (prior, q) in zip(active, infos, outputs):
                q = np.asarray(q, dtype=np.float64)
                score = (c.q_prior_weight * np.log(np.maximum(np.asarray(prior, dtype=np.float64), 1e-12))
                         + 100 * q / c.q_temperature)
                obs = info.observation
                player = int(obs["player"])
                value = (float(obs["scores"][player] - obs["scores"][1 - player])
                         + 100 * float(q[int(np.argmax(score))])) / 100
                if c.crn_leaf == "q":
                    value = math.tanh(value)
                values[job] = value if player == root else -value
        return values

    def _crn(self, info, moves, mean, belief, root) -> SearchResult:
        """Paired comparison of the prior's top candidates on common sampled worlds."""
        c = self.config
        prior, prior_value = self._prediction(info, moves, mean)
        prior = np.asarray(prior, dtype=np.float64)
        root_q = None
        if c.crn_reply == "q" or c.crn_shrink_tau > 0:
            score, root_q = self._q_pick(info, moves, mean)
        if c.crn_reply == "q":   # rank (and prior) by the Q agent's score
            prior = np.exp(score - score.max())
        prior = prior / prior.sum()
        k = min(c.crn_candidates, len(moves))
        candidates = np.argsort(-prior, kind="stable")[:k]
        samples = max(1, c.simulations // k)
        if c.crn_shrink_tau > 0 and samples < 2:
            # One sample has no measurable spread, so shrinkage would return the
            # network's own choice: skip the rollouts (playout-cap "fast" moves).
            return self._q_root(moves, info, mean)
        visits = np.zeros(len(moves), dtype=np.int64)
        totals = np.zeros(len(moves))
        values = np.zeros((samples, len(candidates)))
        lockstep = (c.crn_lockstep and c.crn_reply == "q" and c.crn_leaf in ("q", "qraw", "marginraw")
                    and hasattr(self.model, "predict_q_many")
                    and (c.crn_leaf != "marginraw" or hasattr(self.model, "predict_margin_many")))
        worlds, seeds = [], []
        for s in range(samples):
            worlds.append(self.simulator.determinize(info, belief.sample()))
            seeds.append(int(self.rng.integers(0, 2**63 - 1)))
            if not lockstep:
                for j, action in enumerate(candidates):
                    values[s, j] = self._crn_rollout(worlds[s], root, moves[action], seeds[s])
        if lockstep:
            values = self._lockstep_values(worlds, root, candidates, moves, seeds)
        for j, action in enumerate(candidates):
            totals[action] += values[:, j].sum()
            visits[action] += samples
        visited = visits > 0
        q = np.where(visited, totals / np.maximum(1, visits), 0.0)
        selected = int(candidates[int(np.argmax(q[candidates]))])
        if c.crn_shrink_tau > 0 and len(candidates) > 1:
            centred = 100 * (values - values.mean(axis=1, keepdims=True))   # points
            evidence = centred.mean(axis=0)
            se2 = (centred.var(axis=0, ddof=1) / samples if samples > 1
                   else np.full(len(candidates), np.inf))
            se2 = np.maximum(se2, 1e-6)
            prior_mean = 100 * root_q[candidates]
            prior_mean = prior_mean - prior_mean.mean()
            tau2 = c.crn_shrink_tau ** 2
            posterior = (prior_mean / tau2 + evidence / se2) / (1 / tau2 + 1 / se2)
            selected = int(candidates[int(np.argmax(posterior))])
            if c.crn_reply == "q":
                # Policy target: the Q agent's softmax with each searched candidate's
                # value replaced by its shrunk estimate (not the noisy raw mean).
                z = score.astype(np.float64).copy()
                z[candidates] += (posterior - prior_mean) / c.q_temperature
                policy = np.exp(z - z.max())
                return SearchResult(moves, policy / policy.sum(), visits, float(q[selected]), 0,
                                    selected, np.asarray(root_q, dtype=np.float64))
        # Improved policy as in Gumbel AlphaZero: completed Q-values (unsearched
        # candidates get the prior-weighted mix value) added to the prior logits.
        mass = float(prior[visited].sum())
        v_mix = (prior_value + samples * float((prior[visited] * q[visited]).sum()) / mass) / (
            1 + samples)
        completed = np.where(visited, q, v_mix)
        z = np.log(np.maximum(prior, 1e-12)) + self._sigma(completed, visits)
        policy = np.exp(z - z.max())
        # With the Q agent's values available, report them (the network's own estimates,
        # not the sampled ones) so self-play can bootstrap TD targets from them.
        return SearchResult(moves, policy / policy.sum(), visits, float(q[selected]), 0, selected,
                            None if root_q is None else np.asarray(root_q, dtype=np.float64))

    def _q_root(self, moves, info, mean) -> SearchResult:
        """No search: rank candidates by the policy prior plus the Q head."""
        c = self.config
        win = None
        if hasattr(self.model, "predict_qwin"):
            prior, q, win = self.model.predict_qwin(info, moves, mean)
        else:
            prior, q = self.model.predict_q(info, moves, mean)
        q = np.asarray(q, dtype=np.float64)
        log_prior = c.q_prior_weight * np.log(np.maximum(np.asarray(prior, dtype=np.float64), 1e-12))
        if c.q_objective == "win":
            if win is None:
                raise ValueError("search.q_objective win needs a network with model.win_head")
            obs = info.observation
            unseen = int(obs["bag_size"]) + int(obs["opponent_rack_size"])
            sigma = c.q_sigma_a + c.q_sigma_b * unseen
            points = sigma * math.sqrt(2 * math.pi) * (np.asarray(win, dtype=np.float64) - 0.5)
            score = log_prior + (points + c.q_win_tiebreak * 100 * q) / c.q_temperature
        elif c.q_future_scale != 1.0:
            now = np.array([m.score for m in moves], dtype=np.float64)
            score = log_prior + (now + c.q_future_scale * (100 * q - now)) / c.q_temperature
        else:
            score = log_prior + 100 * q / c.q_temperature
        if c.q_leave_bonus > 0 and int(info.observation["bag_size"]) >= 7:
            score = score + c.q_leave_bonus * self.simulator.leave_values(
                info.observation, moves) / c.q_temperature
        policy = np.exp(score - score.max())
        selected = int(np.argmax(score))
        return SearchResult(moves, policy / policy.sum(), np.zeros(len(moves), dtype=np.int64),
                            float(np.clip(q[selected], -1, 1)), 0, selected, q,
                            None if win is None else np.asarray(win, dtype=np.float64))

    def run(self, info: InformationState, moves=None, belief: RackBelief | None = None,
            root_features: np.ndarray | None = None):
        """Search from ``info``. ``root_features`` overrides the root belief features
        (used by Reanalyse, which stores them but not the belief's particles)."""
        self.nodes = {}
        self._root_noise = None
        config = self.config
        use_belief = config.method == "belief"
        mean = self._belief_input(info, belief) if belief is not None else None
        if root_features is not None:
            mean = np.asarray(root_features)
        if not use_belief or belief is None:
            belief = RackBelief(info, config.particles, self.rng)
        root = info.observation["player"]
        first_world = self.simulator.determinize(info, belief.sample())
        if moves is None:
            moves = self.simulator.legal_moves(first_world, self.rng)
        legal = tuple(moves)
        moves = shortlist(tuple(moves), config.candidates, info.observation, config.shortlist)
        if mean is None:
            mean = self._belief_input(info, belief)
        bag = int(info.observation["bag_size"])
        if config.endgame_playout and bag == 0 and len(moves) > 1 and self.model is not None:
            return self._endgame(info, moves, belief, root)
        lo = max(1, config.peg_max_bag) + 1 if config.peg_one else 1
        if (config.pegsim_bag and lo <= bag <= config.pegsim_bag and len(moves) > 1
                and self.model is not None):
            return self._pegsim(info, moves, mean, root)
        if (config.peg_one and 1 <= bag <= max(config.peg_max_bag, config.peg_sample_bag)
                and len(moves) > 1
                and self.model is not None):
            return self._peg_one(info, moves, mean, root)
        if (config.csim_lo and config.csim_lo <= bag <= config.csim_hi and len(moves) > 1
                and self.model is not None):
            return self._csim(info, legal, moves, mean)
        if (config.msim_lo and config.msim_lo <= bag <= config.msim_hi and len(moves) > 1
                and self.model is not None):
            return self._msim(info, moves, mean, belief, root)
        if config.root_selection == "q":
            if 0 < bag <= config.crn_bag and len(moves) > 1:
                return self._crn(info, moves, mean, belief, root)
            return self._q_root(moves, info, mean)
        if config.root_selection == "crn" and len(moves) > 1:
            return self._crn(info, moves, mean, belief, root)
        gumbel = config.root_selection == "gumbel"
        if not gumbel and config.root_noise_fraction > 0 and len(moves) > 1:
            self._root_noise = self.rng.dirichlet(np.full(len(moves), config.root_noise_alpha))
        determinization = config.method in ("pimc", "neural_determinization")
        # Equal fixed-world budgets; all methods use exactly config.simulations rollouts.
        determinizations = min(4, max(1, config.simulations // max(1, len(moves))))
        worlds = [self.simulator.determinize(info, belief.sample())
                  for _ in range(determinizations)] if determinization else []

        def simulate(simulation, forced=None):
            tree_id = simulation % determinizations if determinization else None
            world = (worlds[tree_id] if determinization
                     else self.simulator.determinize(info, belief.sample()))
            self._simulate(world, root, 0, moves, mean, tree_id, forced)

        selected = None
        if gumbel and len(moves) > 1:
            prior, prior_value = self._prediction(info, moves, mean)
            policy, selected = self._gumbel(moves, np.asarray(prior, dtype=np.float64),
                                            float(prior_value), simulate)
        else:
            for simulation in range(config.simulations):
                simulate(simulation)
            policy = None
        visits, totals = self._root_stats(len(moves))
        if policy is None:
            policy = visits / visits.sum()
            if gumbel:
                selected = 0
        chance_outcomes = sum(len(chance.outcomes) for node in self.nodes.values()
                              for chance in node.chance.values())
        return SearchResult(moves, policy, visits, float(totals.sum()) / visits.sum(),
                            chance_outcomes, selected)

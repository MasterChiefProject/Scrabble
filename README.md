# Corvid

[![CI](https://github.com/WillNguyen228/CorvidScrabble/actions/workflows/ci.yml/badge.svg)](https://github.com/WillNguyen228/CorvidScrabble/actions/workflows/ci.yml)

Corvid is a Scrabble agent that learns to play from scratch by self-play. It starts from
random weights and never sees human games, engine games or hand-made rack values. Its
network is small, with about 227,000 parameters, and it searches only near the end of the
game. Even so, it plays about even with Quackle's championship player.

RackZero is the training framework in this repository (the `rackzero` Python package).
Corvid is the agent it produced.

**Play it:** [browser demo](https://willnguyen228.github.io/CorvidScrabble/). Play against Corvid,
or open **Game replays** to step through Corvid's games against championship Quackle.

## Results

All matches use Corvid's iteration-50 network
([`results/checkpoints/corvid-it50.pt`](results/checkpoints/corvid-it50.pt)) and the WOW24
word list. Games are played in seat-swapped pairs. Rows against the same opponent with and
without Corvid's own simulation use the same deals. Brackets are 95% intervals.

| Opponent | Corvid setup | Games | Corvid win rate | Spread per game |
| --- | --- | ---: | ---: | ---: |
| Quackle championship (20 s/move) | Network only | 1,000 | 43.1% | |
| Quackle championship (20 s/move) | Network + late-game search | 1,000 | 48.0% [44.9, 51.1] | +3.7 |
| Quackle championship (20 s/move) | + Corvid's own simulation | 1,000 | 48.6% [45.5, 51.7] | +6.9 |
| MAGPIE (10 s/move) | Network + late-game search | 400 | 37.1% [32.5, 42.0] | −19.5 |
| MAGPIE (10 s/move) | + Corvid's own simulation | 400 | 45.0% [40.2, 49.9] | −1.6 |

Corvid's own simulation is a two-ply Monte Carlo search that uses only Corvid's learned
rack values. Against MAGPIE it removes most of Corvid's points deficit. Against Quackle it
adds little.

## How Corvid works

- **Network.** A 32-channel, 4-block ResNet reads the board, Corvid's rack, a belief about
  the opponent's rack and the score. It predicts the final spread, the margin and the
  chance of winning. A Q head scores each candidate move.
- **Training.** Corvid plays 3,000 games against itself per iteration, for 100
  iterations (about 50 hours on one A100). Its values are trained with TD(λ = 0.7).
  Each target is corrected for the luck of the tile draw: the value of the best move
  after the actual draw minus the mean over 8 redraws.
- **Moves.** A shortlist of 32 moves is scored by the Q head. Half are chosen by score
  and half by score plus a simple rack heuristic.
- **Hidden tiles.** A particle filter tracks the unseen tiles. The opponent's rack is
  treated as uniform over them.
- **Search.** There is no search for most of the game. With 1 to 4 tiles in the bag,
  Corvid uses an exact one-tile solver and a short common-random-number simulation. With
  the bag empty, it uses an endgame solver.
- **Corvid's own simulation (CSIM).** An optional two-ply simulation written in C++. It
  uses Quackle only for the rules and move generation. All values come from a rack-value
  table read out of Corvid's network
  ([`python/rackzero/csim.py`](python/rackzero/csim.py)).

## What Corvid knows

We studied what the network has learned, following the AlphaZero concept-probing work.

- **Probes** ([`scripts/probe_concepts.py`](scripts/probe_concepts.py)) test which Scrabble
  concepts can be read from each layer. Corvid encodes the current position well, for
  example the best score available and whether a bingo is possible. It does not encode
  the opponent's hidden tiles or best reply beyond what its input already shows.
- **Rack values** ([`scripts/corvid_leaves.py`](scripts/corvid_leaves.py)) are read out of
  the Q head for every possible leave. They rank leaves much like MAGPIE's table
  (correlation 0.89). They are only about half as large, and they were still growing
  when training ended.
- **Style** ([`scripts/probe_extras.py`](scripts/probe_extras.py)) moves toward Quackle's
  over training. Corvid first learns to score, then slowly learns to keep good tiles.
- **Concept discovery** ([`scripts/probe_discovery.py`](scripts/probe_discovery.py))
  searches for ideas Corvid uses where it disagrees with Quackle, with causal tests.

## Quick start

You need Python 3.10+, a JDK 17+, CMake and a C++17 compiler. A CUDA GPU is needed for
training but not for play or evaluation.

```bash
python -m pip install -e ".[learning]"
python -m scrabble_gym.build                 # Java rules engine

git clone https://github.com/quackle/quackle.git third_party/quackle
git -C third_party/quackle checkout 35e11bb21a3bf362c533541d0b5fe8ad92a0c08f
python -m scrabble_gym.quackle_build         # native move generator, Quackle opponent, CSIM
```

Corvid was trained on the WGPO WOW24 word list. It is not bundled. Download it from
wordgameplayers.org, check its terms, and save it as `WOW24v3.zip` in the repository
root.

**Play locally** against Corvid and championship Quackle, then open http://127.0.0.1:8765/:

```bash
python scripts/corvid_server.py --port 8765 --checkpoint results/checkpoints/corvid-it50.pt
```

**Evaluate** Corvid against Quackle's championship player:

```bash
python evaluate.py --checkpoint results/checkpoints/corvid-it50.pt --opponents quackle-sim \
  --quackle-seconds 20 --games 200 --seed 80000 --workers 8 --device cpu \
  --set search.q_objective=spread --set search.movegen=quackle \
  --set search.peg_one=true --set search.pegsim_bag=4 \
  --set search.endgame_solver=true --set search.solver_width=40 --set search.solver_depth=12
```

Other opponents are `quackle` (static), `macondo`, `macondo-sim` and `magpie`. Macondo and
MAGPIE must be installed separately (see [`python/rackzero/magpie.py`](python/rackzero/magpie.py)).

**Add Corvid's own simulation** by exporting its rack values once, then switching CSIM on
for bags of 8 to 59 tiles:

```bash
python scripts/corvid_leaves.py --keys <leave list CSV> --contexts 4 --output runs/leaves/corvid-it50.csv
python evaluate.py ... --set search.csim_lo=8 --set search.csim_hi=59 \
  --set search.csim_leaves=$PWD/runs/leaves/corvid-it50.csv
```

`--keys` takes any CSV whose first column lists the leaves to value. Only that column is
read.

**Train** a new Corvid from scratch with the same recipe:

```bash
python train.py --config configs/corvid.yaml --set runtime.device=cuda
```

Runs are written to `runs/` and can be resumed with `python train.py --resume runs/<run>`.
For a quick check of the whole pipeline without a word list, use `configs/smoke.yaml`.

## Repository map

| Path | Contents |
| --- | --- |
| [`python/rackzero/`](python/rackzero/) | Corvid: network, search, beliefs, self-play, training, evaluation, CSIM |
| [`python/scrabble_gym/`](python/scrabble_gym/) | Gymnasium interface to the Java rules engine; Quackle build and server |
| [`native/quackle/`](native/quackle/) | C++ bridge to Quackle: move generation, solvers, CSIM (GPL-3.0) |
| [`src/`](src/) | Java rules engine and dictionary service |
| [`docs/`](docs/) | Browser demo (GitHub Pages), including Corvid in JavaScript |
| [`scripts/`](scripts/) | Servers, analysis, probes and the knowledge-extraction study |
| [`configs/`](configs/) | Training configurations; `corvid.yaml` is Corvid's recipe |
| [`results/`](results/) | Key checkpoints, run metrics, match and study records |
| [`presentation/`](presentation/) | Talk notes, technical reference and charts |
| [`reports/`](reports/) | Literature reviews on Scrabble AI and explainability |

## Documentation

- [RackZero guide](docs/RACKZERO.md): setup, architecture, commands and options.
- [Technical reference](presentation/TECHNICAL_REFERENCE.md): Corvid's exact settings and results.
- [Rules engine, browser demo, Gym interface, DQN and Quackle bridge](docs/ENGINE.md).
- [Audit and results report](docs/RACKZERO_REPORT.md) and [AlphaZero reference review](docs/ALPHAZERO_REFERENCE.md).
- [A100 / NCSA Delta guide](docs/A100_TRAINING.md) and [scaling plan](docs/SCALING_PLAN.md).

## Tests

```bash
python -m unittest discover -s tests/python      # Python (Quackle tests skip if it is not built)
npm run check:web && npm run test:web            # browser engine and Corvid parity (Node 20+)
mvn verify                                       # Java rules engine
```

## Licensing

The project code is under the MIT license. Quackle and the bridge in `native/quackle`
are GPL-3.0-or-later; their notices are in `third_party/quackle/LICENSE` and
`native/quackle/LICENSE`. The browser's demo dictionary comes from the CMU Pronouncing
Dictionary (`docs/CMUDICT-LICENSE.txt`). Tournament word lists such as WOW24, CSW and
NWL are not included and must be obtained under their own terms.

## Origins

The project began as a university Book Scrabble assignment
([MasterChiefProject/Scrabble](https://github.com/MasterChiefProject/Scrabble)). The Java
rules engine, dictionary service and browser game come from that work. RackZero and
Corvid were built on top of it.

# Corvid: a self-learning Scrabble engine — talk notes

Corvid = the `tdxwin` run (TD(λ) self-play from random weights, morphy, 2026-11-27 to 11-29).
"Best model" = iteration 50, moves chosen by expected spread. Charts are in `charts/`
(rebuild with `python presentation/make_charts.py`). Numbers marked *approx.* are from memory, not our runs.

---

## 1. Title: CORVID: A Self-learning Scrabble Engine
- One line: a 227k-parameter network that taught itself Scrabble from the rules and a word list, and now plays championship Quackle about even (Macondo's simming bot and MAGPIE are still clearly stronger).

## 2. Inspiration: AlphaZero
- AlphaZero learned chess, shogi and Go from the rules alone, by self-play plus Monte Carlo tree search, and beat the best engines.
- Our question: can an agent learn Scrabble the same way, with no expert games and no hand-tuned tile values?
- Short answer to come: yes, but the AlphaZero recipe itself did not work; a TD-Gammon-style recipe did.

## 3. How Scrabble differs from chess and Go
| | Chess / Go | Scrabble |
|---|---|---|
| Information | Perfect: both sides see everything | Hidden: you cannot see the opponent's 7 tiles or the bag order |
| Chance | None | Every turn you draw random tiles; luck decides many games |
| Moves per turn | ~35 (chess), ~250 (Go) | Hundreds to thousands of legal placements, plus exchanges and pass |
| Goal | Win the position | Score more points; the value of a move is points now + the tiles you keep |
| Game length | 40–200 moves | ~24 moves total (about 12 each) |

- Rules in brief: 15×15 board with premium squares, 100 tiles (2 blanks), 7-tile racks, +50 bingo for using all 7 tiles, unplayed tiles count against you at the end.
- How experts play: maximize **equity** = score + value of the leave (the tiles kept). Keep S's and blanks, balance vowels and consonants, dump Q and duplicates, exchange a bad rack, open or close the board depending on the score, and calculate the endgame exactly once the bag is empty.
- Takeaway for the audience: even perfect play loses often. Our best agent beats a weak greedy player only 2 games in 3.

## 4. Current best engines
| Engine | Evaluation | Search |
|---|---|---|
| **Quackle** (open-source, C++) | Static equity: score + a table of leave values for every rack leave (8 MB), plus hand rules | Championship player: top ~14 moves simulated 2 plies ahead over sampled opponent racks and draws (40–100 iterations each); simulates to the end of the game with ≤14 tiles in the bag; exact endgame solver |
| **Macondo** (Go; powers Woogles' BestBot) | Leave values learned from self-play | Simulation (up to 1,000 iterations per candidate), exact pre-endgame and endgame solvers |
| **MAGPIE** (C; successor by the same group) | Learned leave values | Simulation, pre-endgame solver at 1–4 tiles, endgame solver |

- All three: a fast static evaluator plus heavy Monte Carlo simulation plus exact solvers. None uses a deep network to choose moves.
- We play all of them on the same lexicon (WOW24, 195,383 words); we built the word graphs ourselves.

## 5. The AlphaZero approach, and why it failed — chart `01_alphazero_vs_td.png`
- What we built: ISMCTS/PUCT search (sampling the hidden tiles), network with policy + value heads, targets = search visit counts and the game result.
- From scratch, after 20 iterations it lost to greedy (32%) and to Quackle static (24%).
- Starting from imitation of Quackle (warm start) helped, but then self-play stalled: "search barely beat the raw policy; distilling it made the policy worse."
- Why (our diagnosis):
  1. **Luck swamps the value target.** The ±1 game result is mostly tile luck; with ~24 moves per game, the network gets almost no signal per position.
  2. **Search is weak here.** 32 simulations over hundreds of legal moves and random draws give noisy visit counts, so the policy targets are noise too.
  3. **Too slow to compensate.** About 300 games an hour, 2 s per move, and over-training on scarce data made the network worse (controlled test: 50 samples per position lost by 159 pts/game to greedy vs 64 at 8 per position).

## 6. Handling chance: hidden tiles, the opponent's rack, and luck
Scrabble has two kinds of uncertainty: what the opponent holds, and what you will draw. We handle it in three places.

**a) What the agent believes about the opponent's rack (exact tile counting + a particle filter)**
- **Tile counting is exact.** Unseen tiles = the 100-tile set minus the board minus our rack. They are split between the opponent's rack (7 tiles) and the bag; the agent never sees which.
- **Belief = a Rao-Blackwellized particle filter** (32 particles) over the opponent's rack. Each particle says "the opponent holds a random m-subset of this group of unseen tiles". The prior is one group: m = 7 out of all unseen tiles.
- **Exact Bayes updates every turn**: when the opponent plays tiles, exchanges, or draws, the weights use the multivariate hypergeometric probabilities. No letter is ever guessed, so tile counts are always consistent. When we exchange, the tiles we threw back cannot be on the opponent's current rack (the engine draws before it returns tiles), and the filter knows this.
- **What the network sees**: unseen tile counts, the expected opponent rack, and P(opponent holds at least one of each letter), e.g. "chance they hold an S". This matters most late in the game, when few tiles are left.
- **Opponent modelling we tested and turned off**: weighting racks by "players keep their best tiles" predicted real racks *slightly worse than uniform*, so the uniform model (`belief_beta = 0`) stayed. Published work on Macondo found the same low ceiling: even knowing the opponent's exact leave every turn was only worth about 53% wins.
- Fairness: Corvid gets exactly what a human sees. The engines get the same information (unseen tiles, no peeking at our rack); none is told the game history.

**b) Probability inside the search (play-time)**
- **Empty bag**: the opponent's rack is known exactly from tile counting, so the endgame is perfect-information and solved exactly.
- **1 tile in the bag**: there are only a few possible worlds (each unseen tile could be the one in the bag). The solver enumerates every one with its exact probability, solves each endgame, and picks the move with the best expected result.
- **2–7 tiles (pegsim)**: too many worlds to enumerate, so it samples them: deal the unseen tiles to the opponent's rack and the bag at random, consistent with tile counting. **Common random numbers**: every candidate move is tested on the same sampled worlds, so differences between moves are not drowned out by lucky draws. Each simulated player only sees its own tiles (no cheating rollouts).

**c) Accounting for luck in training**
- **TD bootstrapping** already averages over draws: the network's estimate one move later is an average over all the racks that could come.
- **Luck-adjusted targets**: after each draw we measure how lucky it was: the value of the best move with the rack actually drawn, minus its average over **8 resampled draws** from the same unseen tiles. That luck is subtracted from the TD target, so a move is not credited for the good tiles that followed it, or blamed for bad ones. (In the earlier runs this was td4, the variant with the best-calibrated values and move quality.)
- **Win probability is learned, not guessed**: a separate head predicts P(win) with its own TD(λ) target, so the agent can trade spread for safety when ahead and take risks when behind.

**d) Accounting for luck in testing**
- **Paired, seat-swapped deals**: each deal (a fixed seed for the tile order) is played twice with the seats swapped, so both players get the same tiles once. This also cancels the first-move advantage, which is large: in one 1,000-game match Corvid won 54% when it moved first and 41% when it moved second.
- **The same deals for every checkpoint and setting**, so differences come from the agent, not the tile draws.
- **Large samples with confidence intervals**: luck makes ±10 points of noise at 100 games and ±3 at 1,000, so headline claims use 1,000 games with 95% Wilson intervals, on fresh seeds never used to choose settings.
- **Paired same-position tests** for search settings: replay the identical pre-endgame position under each setting. About 4–5× less noise than full games.
- **Limit we could not remove**: Quackle's simulation uses its own random seed, so even same-deal games diverge once it plays differently. That is why our full-game and paired-test numbers can disagree by a couple of points.

## 7. Why TD(λ): TD-Gammon
- Backgammon is also a dice game. TD-Gammon (Tesauro, 1992) learned it from self-play with a neural network and TD(λ), no search, and reached world-class level.
- Two properties we wanted:
  - **Bootstrapping cuts the luck noise.** Instead of learning only from the final result, each position learns from the network's estimate a move later, which already averages over many possible draws.
  - **Chance explores for free.** Random tiles push self-play into varied positions, so little explicit exploration is needed.
- And it is cheap: a one-move evaluation per turn instead of a tree search, so ~4,000 games an hour on the training server, against ~300 for the AlphaZero pipeline (on a laptop, so not a like-for-like comparison).

## 8. What is TD(λ)? What λ did we use? Does the class material apply?
- TD(0): move V(s) toward r + V(s'). Low variance, but biased by the current estimate.
- Monte Carlo: move V(s) toward the actual final return. Unbiased, but very noisy in a luck game.
- **TD(λ)** blends them: the λ-return G = (1−λ)·(one-step bootstrap) + λ·(the λ-return from the next step). λ = 0 is TD(0), λ = 1 is Monte Carlo.
- **Our λ = 0.7** (unchanged across all runs; td2 tried a lower λ and saw no gain).
- Class concepts that apply directly:
  - **Forward view = backward view.** We compute the λ-return after each game (forward view). It is equivalent, offline, to accumulating eligibility traces backward; we do not keep an explicit trace vector.
  - **On-policy control, SARSA(λ)-like.** The bootstrap uses Q of the move actually played next, not the max.
  - **ε-greedy exploration** (ε = 0.1), plus sampling the first 8 plies at temperature 1 for opening variety.
  - **Function approximation + experience replay** (from DQN).
  - **Afterstate values**, as in TD-Gammon: Q scores each candidate move, so choosing a move is argmax Q.
- Where we go beyond class: **luck-adjusted targets** (next slides), and a separate win-probability head trained with its own TD(λ) target.

## 9. Setup — architecture, state, heads, candidates, objective
- **State** (only what the player can see): board as 32 planes (26 letters, blank, occupied, 4 premium types); own rack counts; unseen-tile counts and a belief over the opponent's rack (particle filter); scores, bag size, turn counters, the opponent's last move.
- **Network**: ResNet, 32 channels × 4 residual blocks, 226,693 trained parameters (0.9 MB). Board features are pooled over each candidate move's squares and combined with move features (score, tiles used, bingo, leave counts, vowel balance).
- **Heads**: policy (scores each candidate), value (game result), margin (final spread), **Q** (spread-to-go for each candidate move), **win** (probability of winning after each candidate).
- **Candidate moves**: the C++ move generator lists every legal move; a 32-move shortlist (16 highest-scoring + 16 by score plus a simple leave rule: blank +5, S +2, penalties for duplicates and vowel imbalance). This rule only filters candidates; the network ranks them. *Mention it honestly: it is the one piece of hand-written Scrabble knowledge.*
- **Move choice**: argmax of Q (expected spread) among the 32; the endgame (empty bag) plays out every candidate against the opponent's worse of its 2 best replies (an endgame search, not an exhaustive solver); optionally the 1-tile pre-endgame solver and pegsim.
- **Training objective**: sum of 5 losses: policy cross-entropy + value MSE + margin MSE + **Q MSE (on the move played, vs its TD(λ) target)** + **win BCE (vs its TD(λ) win target)**.

## 10. How it learns — the loop
1. **Self-play**: 16 CPU workers play 3,000 games per iteration with the current network (ε = 0.1).
2. **Targets**: after each game, compute every position's TD(λ) spread and win targets, with luck adjustment.
3. **Replay buffer**: positions go into a 500,000-position buffer (about 7 iterations' worth).
4. **Training**: 360 Adam steps of batch 512 (each new position sampled about twice), learning rate 0.001 on a cosine decay to 5%, gradient clip 5.
5. Repeat: 100 iterations = 300,000 games in about 50 hours on one GPU, mostly CPU self-play time.

## 11. How it learns at the micro level — one episode
Notation, for player p at ply i (their next turn is j = i + 2):
- s_i = p's spread (own score − opponent's) before the move
- Q_j = the network's Q for the move p actually plays at turn j (in points/100)
- L_j = **luck** of the rack p drew for turn j: the value of the best move with the rack actually drawn, minus its average over 8 resampled draws from the same unseen tiles

Spread target (computed backward from the end of the game):

    G_i = (s_j − s_i) + 100·(Q_j − L_j) + λ·(G_j − 100·Q_j)
    last turn:  G_i = final spread − s_i

- With no luck (L_j = 0) this is the textbook λ-return: the points gained over the next round + (1−λ)·bootstrap + λ·the later return.
- **Luck adjustment**: if p drew a great rack (say worth 12 points more than average), those 12 points are subtracted from the bootstrap, so the earlier move is not credited for the lucky draw.

Win target: G_i = (1−λ)·W_j + λ·G_j, where W_j = P(win) the network gave the move played; last turn = 1 / 0.5 / 0 for win / tie / loss.

Worked example (illustrative numbers, λ = 0.7). Our move at turn i, spread +10. At our next turn j, spread is +4 (the opponent outscored us by 6), our chosen move there has Q_j = +0.08 (8 points to go), we drew a rack 5 points better than average (L_j = 0.05), and the later return was G_j = +14.
- G_i = (4 − 10) + 100·(0.08 − 0.05) + 0.7·(14 − 8) = −6 + 3 + 4.2 = **+1.2 points** (target 0.012).
- Gradient step: Q(s_i, move played) moves toward 0.012 by MSE; the other 31 candidates' Q values get no direct target (they learn through shared weights).

## 12. Experimental setup
- **Opponents**: random, greedy (highest score), heuristic (score + the leave rule), dynamic programming (plans 3 of its own moves), DQN (repo's earlier agent), Quackle static, Quackle championship (20 s/turn), Macondo static and simming bot, MAGPIE.
- **Paired, seat-swapped games**: each deal is played from both seats; every checkpoint faces the same deals, so differences come from the network, not the tiles.
- **Sizes and intervals**: 100–1,000 games per match with 95% Wilson intervals; headline claims use 1,000 fresh games. 100 games is ±10 points, which is why single checkpoints are not compared.
- **Shared lexicon**: WOW24 for us, Quackle, Macondo and MAGPIE.
- **Fair information**: no engine sees the other's rack; Quackle's simulation re-samples our rack each iteration.
- **Controls**: Quackle's budget is an iteration count, so machine load does not weaken it; the championship player beats the static one (56–58%), confirming the setup; truncated games are discarded, never counted as wins.
- **Paired same-position tests** for search settings: replay the same pre-endgame position under each setting, about 4–5× less noise than full games.

## 13. Findings: how strong is it? — charts `02_learning_curve.png`, `05_best_model_vs_engines.png`, `06_preendgame_search.png`, `09_scale.png`
- From random weights to Quackle-level in **15 iterations (about 15 hours)**, then a plateau at 43–50% against the championship player.
- Best result: **49.1% [46.1, 52.2] over 1,000 games** against Quackle championship (iteration 50 + exact 1-tile pre-endgame solver), average margin +7 points. Network alone: 43.1%. Caveat: paired tests suggest the solver is worth ~+0.7 points, so most of that 6-point jump is luck.
- Macondo static: 47.1% (51.6% with pegsim), 400 games each. Macondo's simming bot: 37.4% [32.8, 42.2], margin −26, with pegsim (400 games; it sims up to 100 candidates per move and solves pre-endgames and endgames exactly; ~38 min of one CPU core per game). MAGPIE (10 s of simulation per move, pre-endgame solver at 1–4 tiles, endgame solver): 35.0% [30.5, 39.8], margin −25.5, with pegsim. The Macondo simming bot match with the 1-tile solver only: pending.
- All with a network ~100× smaller than AlphaZero's, trained on ~300× fewer games (AlphaZero figures *approx.*), and no simulation before the last 7 tiles.

## 14. Results against the repo's agents — charts `03_repo_agents.png`, `04_vs_quackle_static_all_agents.png`
- Corvid (iteration 25) beats dynamic programming 72%, greedy 66%, heuristic 62% (200 games each). Every interval excludes 50%.
- Why DP loses to greedy-like play: it plans with its own tiles only, ignoring draws and the opponent, so it holds tiles back.
- DQN: the repo's trained DQN lost to Quackle static 10–16% (worse than greedy's 39%); its checkpoint is not on the training machine, so we have only a 40-game match against an untrained DQN (Corvid 62.5%). Chart 04 puts every agent against the same opponent, Quackle static.
- Baselines vs Quackle championship (50 games each, 20 s/turn): heuristic 34% (−31/game), greedy 26% (−49), DP 22% (−81), trained DQN 14% (−113). Corvid: 43% network only, 49% with the 1-tile solver. Caveat: intervals ±12 points; the DQN was trained on the demo word list, not WOW24.

## 15. Results against the best engine — chart `05_best_model_vs_engines.png`
- About even with Quackle championship and Macondo static. Clearly behind the two full-simulation engines: Macondo's simming bot 37.4% (38.3% without pegsim) and MAGPIE 35.0% (37.6% without pegsim), about −21 to −26 points a game. Pegsim does not help against either. Both think far longer per move (MAGPIE 10 s, Macondo up to 120 s) and simulate every move of the game, where Corvid only searches in the last few tiles.

## 16. A different playing style? — chart `08_style.png`
- A classifier tells Corvid's moves from Quackle's 84% of the time; it cannot tell Quackle's own two calls apart (51%). So the difference is systematic, not noise.
- Corvid scores ~3 more points and plays ~0.3 more tiles per move, exchanges a third as often, keeps twice as many duplicate letters, and spends S's readily. Bingo and blank rates are the same.
- Examples (rack, bag):
  - EGKLSUZ: Corvid ZUKES 48 (spends the S); Quackle ZUKE 34, keeping EGLS.
  - AAEEFIS: Corvid FEASE 43; Quackle FEAT 29, keeping AEIS.
  - ENNPQRS: Corvid PEN 21; Quackle exchanges NNQ for 0 points.
  - AFLLOQS (first move): Corvid FALLS 24, keeping OQ; Quackle exchanges FLOQ.
  - AIKNOY?: Corvid OKAYING 71 (spends the blank); Quackle YOK 40, keeping AIN? for later.
- Style, not weakness: in the opening and middle game these choices cost ~0.25% win chance per position, within noise. In the pre-endgame the same habits do cost.

## 17. Where Corvid failed — chart `07_phase_gap.png`
- **Opening and middle game**: about even with Quackle. **Late game (7–19 tiles)**: slightly better.
- **Pre-endgame (1–6 tiles in bag)**: −5.6% win chance per position, **~55% of the whole deficit**. **Endgame**: ~20%.
- Why: Quackle switches to simulating every candidate to the end of the game at ≤14 tiles in the bag; Corvid kept making one-move network estimates. These are the moves where exact tile counting (who goes out first, which tiles get stuck) matters most.
- What the experiments taught us:
  - Exact search helps a little: the 1-tile pre-endgame solver took 43.1% → 49.1% in full games, but paired-position tests put it at about +0.7 points, and it gave corvid2 nothing (45.0% without vs 43.4% with, same deals). The jump was mostly noise.
  - Late-game search tested on paired positions (Dec 6): big-budget endgame solver +0.7 ± 0.3; pegsim at bag ≤ 4 +2.6 ± 0.6; exact 2-tile solver +1.2 ± 0.5. Worth about +3–4 points per game in total: real, but nowhere near the 25-point deficit to MAGPIE.
  - Search that plays positions out with our own network inherits the network's errors; more simulation (4× budget) added nothing, and mid-game lookahead hurt.
  - pegsim (simulation to the end) helped +3.7 points in paired tests but not in full games (47.5%).
- **The ceiling**: the network's judgement already matches Quackle's mid-game; what remains is search in the last few tiles plus the luck floor of the game. More training did not help (iterations 50–100 were no better), and a small network may limit how well it judges endings. Neither a fine-tune on searched moves (≤2 points) nor an 8× bigger network with lower-noise targets (corvid2: 43.4% vs Quackle championship, 36.2% vs MAGPIE, at iteration 100 with the 1-tile solver) closed the gap.

## 18. Advantages
- **No expert knowledge**: learned from the rules and the word list (plus a simple candidate filter); no human games, no leave table.
- **Tiny and cheap**: 0.9 MB network, 150,000 games, ~35 hours on one GPU to reach championship-engine level.
- **Fast**: ~0.14 s per move with no simulation, versus Quackle's 40–100 simulations per candidate.
- **Its own style**: a distinct, measurably different way of playing that costs nothing in the mid-game.
- **Modular**: exact solvers and simulation bolt on at play time without retraining.
- **Predicts win probability directly**, which engines usually get from separate lookup tables.

# Corvid: technical reference

Everything below was checked against the code (`python/rackzero/`), the run config stored in the
checkpoints, and the run logs (`runs/tdxwin-20261127-170251/metrics.jsonl`) on 2026-12-01.
Section 15 lists the numbers that earlier slides got wrong.

---

## 1. One-paragraph summary

Corvid is a Scrabble agent trained **from scratch by self-play** with **TD(λ), λ = 0.7**. A small
convolutional network (**226,693 trained parameters**) reads the position from the mover's point of
view and scores a **shortlist of 32 legal moves**. Its main output is **Q(s, a)**: the expected
final point spread from now on if it plays move *a*. It moves by picking the highest Q, which is a
greedy one-step choice with no tree search, except near the end of the game. The training targets
are **luck-adjusted**: the value of the rack the player actually drew is replaced by the average
value of a re-drawn rack. The opponent's hidden rack is tracked with a **Rao-Blackwellized
particle filter**.

The best model is iteration 50: 150,000 self-play games, about 35 hours on one GPU plus 16 CPU
workers. It plays Quackle's championship player close to even (49.1% over 1,000 games, with a
1-tile pre-endgame search; 43.1% with the network alone on the same deals, and later paired tests
suggest most of that gap is noise). It loses clearly to the two engines that simulate every move (Macondo's
simming bot 37%, MAGPIE 35%).

---

## 2. The problem as a game

- **Players:** two, zero-sum, alternating moves. Each move is one of:
  - place tiles forming words
  - exchange 1–7 tiles (only if the bag holds at least 7)
  - pass
- **Chance:** tile draws from a shuffled bag of 100 tiles (98 letters + 2 blanks).
- **Hidden information:** the opponent's rack (up to 7 tiles) and the bag order. Everything
  else is public.
- **End of game:** the bag is empty and one player goes out, or 6 scoreless turns in a row.
  Standard end-of-game rack adjustments apply.
- **Lexicon:** WOW24 (`WOW24v3.zip`), the NWL-family tournament word list. Quackle, Macondo and
  MAGPIE all used the same list in our matches.
- **Branching factor:** typically hundreds to thousands of legal placements per turn. Games run
  about 23–24 plies (both players' moves combined) in self-play.
- **Objective:** win the game. The network learns two related quantities:
  - *final spread* (points ahead at the end), the main move-selection signal
  - *win probability*, a separate head

  Spread is a lower-variance, denser signal; winning is what counts. Section 7 says which one
  picked moves and when.

---

## 3. What the network sees (input encoding)

Everything is the **mover's own information state**. The actual hidden rack is never an input.

| Input | Size | Encoding |
|---|---|---|
| Board planes | 32 × 15 × 15 | 26 one-hot letter planes, 1 "blank tile" plane, 1 "occupied" plane, 4 fixed premium-square planes (DL, TL, DW, TW) |
| Own rack | 28 | 27 tile counts (A–Z, blank) ÷ 7, plus rack size ÷ 7 |
| Hidden-tile features | 81 | unseen-tile counts (27) ÷ 12; opponent-rack belief: expected count of each tile (27) ÷ 7 and P(opponent holds ≥ 1 of the tile) (27) |
| Public game info | 9 numbers → 12 normalized features | own score, opponent score, bag size, opponent rack size, scoreless-turn count, turn number, opponent's last move score, last exchange size, number of tiles last played |
| Per-candidate move features | 69 per move | move kind (place/exchange/pass, one-hot); score ÷ 50; tiles placed ÷ 7; bingo flag; blanks used; tiles spent (27) ÷ 7; tiles kept (27) ÷ 7; vowels and consonants kept; blank kept; direction; start row and column; word length; letters re-used from the board |

**Unseen tiles** = 100-tile distribution − tiles on the board − own rack. This covers both the bag
and the opponent's rack, since the mover can't tell them apart.

---

## 4. The network (architecture)

```
board planes ─► 3×3 conv (32 ch) ─► + projected context ─► BN, ReLU ─► 4 residual blocks (32 ch) ─► trunk features F (32×15×15)
rack (28) ──► MLP 32 ┐
belief (81) ─► MLP 32 ├─ context (96) ──► (added to the stem as a per-channel bias)
public (12) ─► MLP 32 ┘
position summary: [mean-pool F, max-pool F, context] ─► latent (128)
   ├─► value trunk (128) ─► value (tanh, game result) and margin (final spread / 100)
per candidate move a (×32):
   spatial(a)  = [mean of F over the squares a places tiles on, mean of F over all squares of a's word] ─► 64
   moveenc(a)  = MLP(69 move features) ─► 64
   ctx         = latent ─► 64
   joint(a)    = [spatial(a), moveenc(a), ctx] (192)
   ├─► policy MLP (128 → 1)  : logit
   ├─► Q MLP (128 → 1)       : expected spread-to-go / 100
   └─► win MLP (128 → 1)     : logit of P(mover wins)
```

- **Residual block:** conv3×3 → BN → ReLU → conv3×3 → BN, plus the skip connection, then ReLU.
- **No attention between candidates:** each move is scored independently given the position.
- **No dropout.**

**Trained parameters: 226,693.** The figure 228,178 used in earlier slides also counted 1,485
stored non-trained values: the premium-square layout and batch-norm running statistics.

| Component | Parameters |
|---|---|
| Residual blocks (4) | 74,240 |
| Policy / Q / win MLPs | 24,833 each |
| Latent MLP | 20,608 |
| Value trunk | 16,512 |
| Stem conv + context projection + norm | 12,384 |
| Move encoder | 8,640 |
| Latent → move projection | 8,256 |
| Spatial projection | 4,160 |
| Rack / belief / global encoders | 1,984 / 3,680 / 1,472 |
| Value and margin outputs | 129 each |

Size: about 0.9 MB in fp32. Inference cost is milliseconds per position on a CPU.

---

## 5. Candidate moves (the shortlist)

1. **Generate every legal move.** Quackle's C++ move generator does this; it was switched in
   partway through the run, and the earlier generator was a bit-identical Python one.
2. **Shortlist 32** (`shortlist="mixed"`):
   - the 16 highest-scoring moves, plus
   - the 16 best of the rest by *score + leave rule*, where the leave rule is
     `5·blanks + 2·S − 0.5·(tile points kept) − |vowels − consonants| − duplicates`
   - The pass move and the "exchange all tiles" move are always kept.
3. **The network ranks only these 32.** The leave rule is the **only hand-written Scrabble
   knowledge** in the system. It decides which moves the network gets to consider, never which one
   it plays. Be upfront about it: it means "tabula rasa" is not 100% literal.

---

## 6. How a move is chosen

### Training and default play: no tree search, greedy on Q

For each candidate the network gives Q(a) (spread-to-go ÷ 100) and W(a) = P(win).

- **Spread objective:** score(a) = 100·Q(a) / τ, with τ = 2.
- **Win objective:** convert the win probability to points, then add a small Q tiebreak:
  - σ = 19.1 + 0.876·(unseen tiles)
  - pts(a) = σ·√(2π)·(W(a) − ½)
  - score(a) = [pts(a) + 0.1·100·Q(a)] / τ

  The conversion maps a win probability to an equivalent spread under a normal model of the
  final spread. σ grows with the number of tiles still unseen.
- **Play:** the move with the highest score(a).
- **Search policy:** π(a) = softmax(score(a)). This is what self-play samples from and what the
  policy head learns.
- The policy head's prior is **not** used to pick moves (prior weight = 0).

### Bag empty: endgame playout (used in training and in the headline evaluations)

- The world is fully known: the opponent's rack is exactly the unseen tiles.
- Every shortlisted candidate is played. The opponent then answers with the worst-for-us of its
  2 best replies by Q, and the game is played out to the end with the network.
- The candidate with the best final spread is chosen.
- This is an approximate endgame search, **not** an exhaustive solver; the run's config had
  `endgame_solver = false`.

### Optional test-time searches (not used in self-play)

- **1-tile pre-endgame (`peg_one`), bag = 1:**
  - Take the top 10 candidates.
  - Enumerate every possible last tile, each with its exact probability. Together with the board
    and our rack, that fixes the opponent's rack.
  - Run the endgame for each case and average the results by probability.
- **pegsim, bag 2–7:**
  - Simulate each candidate to the end of the game on sampled worlds. Neither side sees the
    other's rack during the rollouts, and the endgame is solved once the bag empties.
  - The same sampled worlds are used for every candidate (common random numbers).
  - Successive halving drops weak candidates early.
  - Each estimate is shrunk toward the network's own Q.

---

## 7. Self-play

| Setting | Value |
|---|---|
| Games per iteration | 3,000 |
| Iterations | 100 (300,000 games); best model at iteration 50 (150,000 games) |
| Workers | 16 CPU processes, one thread each; the network runs locally in each worker |
| Opening variety | first 8 plies: sample from π (temperature 1) |
| Exploration afterwards | ε = 0.1: sample from π with probability 0.1, else play the best move |
| Positions per iteration | about 70,000 (games ≈ 23.5 plies) |
| Move-choice rule in self-play | **spread** for iterations 1–32, **win** from iteration 33 on (switched by plan when spread stopped improving; the run was resumed from the iteration-32 checkpoint) |
| Move generator | Python generator, then Quackle's C++ generator after about iteration 50 (same moves, 2.5× faster self-play: 4,300 → 11,000 games/hour) |

Games cut off at 200 plies never become training targets; none were truncated in practice.

---

## 8. Training targets (the math)

Notation for one finished game:
- ply *i* is played by player *p*
- *j = i + 2* is *p*'s **next own turn**
- *s_i* = *p*'s spread (own score − opponent score) just before ply *i*

All spread quantities are in points; the network predicts them ÷ 100.

### 8.1 Q target: TD(λ) spread-to-go, luck-adjusted

If *p* moves again at *j*:

```
G_i = (s_j − s_i) + (1 − λ)·100·Q_j + λ·G_j − 100·L_j
```

If ply *i* is *p*'s last turn:

```
G_i = final spread − s_i
```

- **(s_j − s_i):** the real points change across *p*'s move and the opponent's reply.
- **Q_j:** the acting network's Q for the move *p* actually played at *j*. When the endgame
  playout chose the move at *j*, its exact playout value is used instead.
- **G_j:** the recursively computed return from *j* onward.
- **λ = 0.7:** blends the bootstrap Q_j with the longer Monte-Carlo return G_j.
- **L_j (luck):** how much better *p*'s drawn rack at *j* is than an average draw (section 8.2).

The code writes the same thing as `(s_j − s_i) + 100(Q_j − L_j) + λ(G_j − 100·Q_j)`. Targets are
built backward from the end of the game. The loss is applied to **Q of the move actually played**
at ply *i* (section 9).

**Why j = i + 2:** the target for *p*'s move bootstraps from *p*'s own next decision. The
opponent's reply is then part of the observed reward (s_j − s_i), not a value the network has to
negate. This is the "afterstate-to-next-own-decision" form used in TD-Gammon-style training.

### 8.2 Luck L_j

When *p* drew tiles between *i* and *j*:

1. Value of the actual rack: rebuild the position at *j* with *p*'s actual rack, shortlist,
   evaluate Q, and take the best value v(actual).
2. Value of 8 re-draws: keep the tiles *p* didn't play (its leave) and replace the drawn tiles by
   a fresh random draw of the same size. The pool for re-drawing is the tiles that could have been
   drawn: everything not on the board, not in the opponent's rack and not in the leave, i.e. the
   actual draw plus the bag. Compute v for each re-draw.
3. L_j = v(actual) − mean of the 8 re-draw values (÷ 100).

**Interpretation:** this is a **control variate**. E[L_j] ≈ 0 under the draw distribution, so
subtracting it leaves the target unbiased in expectation, but removes most of the
"you drew a blank" noise. Empirically |L| averages **14–15 points** per adjusted ply, which is
large next to a typical move's value differences. The term is 0 at iteration 1, because the Q
head starts at zero.

Related prior work, for questions:
- **Backgammon "luck adjustment"** (GNUbg, JellyFish) and **poker's MIVAT/AIVAT** use the same
  estimator, but for *evaluation*.
- Applying it inside **TD(λ) training targets** appears uncommon; we found no direct precedent.
- **Caveat:** the re-draw pool here uses the true bag contents, which the mover can't see. That
  only affects the variance reduction, not the observation the network gets.

### 8.3 Win target: TD(λ) on P(win)

```
H_i = (1 − λ)·W_j + λ·H_j      (if p moves again at j)
H_i = 1 / 0.5 / 0              (win / tie / loss, on p's last turn)
```

W_j is the win head's P(win) for the move played at *j*, or the playout's exact outcome in the
endgame. No luck adjustment is applied here.

### 8.4 Other targets

- **Value head:** sign of the final margin (+1 / 0 / −1), squared error on a tanh output.
- **Margin head:** final margin ÷ 100, squared error.
- **Policy head:** π from section 6, the softmax of the network's own Q-based scores (a
  self-distillation target). It doesn't steer move choice.

---

## 9. Loss and optimization

```
Loss = CE(π, policy) + (value − z)² + (margin − m/100)²
     + (Q(s, a_played) − G/100)² + BCE(σ(win logit(s, a_played)), H)
```

All weights are 1. Q and win are trained only on the move actually played, as in Q-learning-style
regression.

| Setting | Value |
|---|---|
| Optimizer | Adam, lr 1e-3, weight decay 1e-4 |
| Schedule | cosine decay to 5% of the starting lr over the run |
| Batch | 512 |
| Steps per iteration | about 2 samples per new position: ≈ 275–370 steps of 512 |
| Replay buffer | 500,000 positions, about the last 7 iterations; uniform sampling |
| Gradient clipping | global norm 5 |
| Precision | bf16 autocast on the GPU (one NVIDIA GPU, morphy GPU 1) |
| Initialization | Q and win output layers start at zero (Q ≡ 0, P(win) ≡ 0.5) |

**Loss over training** (total, then policy / value / margin / Q / win):

| Iteration | Total | Policy | Value | Margin | Q | Win |
|---|---|---|---|---|---|---|
| 1 | 4.83 | 3.26 | 0.60 | 0.31 | 0.054 | 0.61 |
| 25 | 2.79 | 1.42 | 0.50 | 0.39 | 0.092 | 0.40 |
| 50 | 3.32 | 1.95 | 0.49 | 0.40 | 0.092 | 0.39 |
| 100 | 3.36 | 1.91 | 0.53 | 0.42 | 0.093 | 0.40 |

Two things worth explaining if asked:
- **Losses rise after the switch to the win objective.** Self-play becomes more varied, so the
  targets are harder to predict, and the policy target becomes flatter.
- **Q loss rises from 0.054.** The targets were near zero at the start, so the low early value
  isn't a sign of accuracy.

**Compute:**
- 50.4 h wall-clock for all 100 iterations; **34.9 h to the best model (iteration 50)**.
- Self-play dominates the time; a gradient step phase takes seconds.
- Before the C++ move generator: about 0.65–0.7 h per iteration. After it: about 0.27 h.

---

## 10. The opponent-rack belief (particle filter)

- **Particles:** 32. Each particle splits the unseen tiles into groups *(tiles, m)*: "the opponent
  holds a uniformly random m-subset of these tiles, the rest are in the bag."
- **Prior:** one group, with m = the opponent's rack size.
- **Updates:**
  - Tiles we exchange can't be on the opponent's current rack; they become an m = 0 group.
  - When the opponent plays or exchanges k tiles, the update is the exact hypergeometric
    likelihood of those tiles coming from its rack.
  - When the opponent draws, its groups gain m.
- **Why Rao-Blackwellized:** each particle only samples the discrete choice of which group
  supplied which tiles. Everything else is handled in closed form, so the filter is exact given
  those choices, and no letter of an unknown tile is ever sampled.
- **Opponent model: uniform.** The played tiles are treated as a random subset of the rack. A
  "keeps good tiles" likelihood (softmax over leave quality, `belief_beta`) was tried and dropped,
  with no measurable gain. Consequence: the belief is close to the uniform-over-unseen prior,
  except for what exchanges and played tiles reveal.
- **What the network gets:** the expected count and P(holds ≥ 1) for each tile type (section 3).
  The filter also samples complete worlds (opponent rack plus bag) for the late-game searches.

---

## 11. Evaluation method

- **Paired seeds, seats swapped:** each deal is played twice, once from each seat, so the tile
  luck is shared across the two games. The game seed fixes the bag order.
- **Win rate:** ties count 0.5; **Wilson 95% intervals**.
- **Margin:** mean final spread, normal-approximation 95% CI.
- **Same-position paired tests** (`scripts/peg_ab.py`) for search ablations: both versions decide
  in the same positions, which are judged on the same simulated continuations (common random
  numbers). Reported as the mean gain in win probability ± standard error.
- **Opponents:**

| Opponent | What it is |
|---|---|
| Quackle static | score + learned leave values ("superleaves"), no search |
| **Quackle championship** | Smart Bogowin: kibitzes about 14 candidates and simulates each 2 plies; with ≤ 14 tiles unseen it plays to the end; endgame player when the bag is empty. "20 s per turn" is mostly an iteration budget (2–5 rollouts per candidate per second, so about 40–100 per candidate) |
| Macondo static (HastyBot) | score + leave values |
| Macondo simming bot | up to 100 candidates, Monte-Carlo sims with a 99% stopping rule, up to 1,000 rollouts per candidate and 120 s per move; sims to the end of the game with ≤ 14 unseen; exact pre-endgame and endgame solvers |
| MAGPIE | 10 s of simulation per move (one thread); pre-endgame solver with 1–4 tiles in the bag; endgame solver |

- **Repo baselines:**
  - greedy: highest score
  - heuristic: score + the leave rule
  - DP: plans 3 of its own moves with a beam of 6, ignoring draws and the opponent
  - DQN: the repo's earlier Double DQN agent

---

## 12. Results

### Main table (iteration 50 unless noted)

| Matchup | Games | Win % (95% CI) | Margin |
|---|---|---|---|
| Network only vs Quackle championship | 1,000 | 43.1 | −5 |
| + 1-tile pre-endgame vs Quackle championship | 1,000 | **49.1** [46.1, 52.2] | **+7.0** [+0.9, +13.1] |
| + 1-tile + pegsim vs Quackle championship | 1,000 | 47.5 [44.5, 50.6] | +2.7 |
| Network only vs Quackle static (iteration 50) | 200 | 54.2 | |
| + 1-tile vs Macondo static | 400 | 47.1 [42.3, 52.0] | −3.5 |
| + 1-tile + pegsim vs Macondo static | 400 | 51.6 [46.7, 56.5] | +2.8 |
| + 1-tile + pegsim vs Macondo simming bot | 400 | **37.4** [32.8, 42.2] | **−26.0** |
| + 1-tile + pegsim vs MAGPIE | 400 | **35.0** [30.5, 39.8] | **−25.5** |
| 1-tile only vs Macondo simming bot | 400 | 38.3 [33.6, 43.1] | −24.7 |
| 1-tile only vs MAGPIE | 400 | 37.6 [33.0, 42.5] | −21.3 |

### Baselines vs Quackle championship (50 games each)

| Agent | Win % | Margin |
|---|---|---|
| Heuristic | 34% | −31 |
| Greedy | 26% | −49 |
| DP | 22% | −81 |
| DQN (trained checkpoint) | 14% | −113 |

Wins: heuristic 17, greedy 13, DP 11, DQN 7 of 50. Intervals are wide (about ±12 points), so only heuristic vs DQN is clearly separated. The DQN is the original schema-1 checkpoint, trained on the demo word list (docs/words.txt) and here playing WOW24 games, so it is somewhat out of its element.
Corvid (iteration 50) for comparison: 43% network only, 49% with the 1-tile solver (1,000 games).

### Head-to-head vs Corvid (iteration 25)

Corvid beats DP 71.8%, greedy 66%, heuristic 61.5%, untrained DQN 62.5%.

### AlphaZero-style self-play from scratch (PUCT tree search, iteration 20; same lexicon and engine)

| Opponent | Win % |
|---|---|
| Greedy | 32% |
| Heuristic | 33% |
| Quackle static | 24% |

TD(λ) at iteration 25 scored 66%, 61.5% and 50.5% against the same three.

### Search ablations (paired positions, bag 2–7, vs Quackle championship's choices)

| Search | Win-probability gain (± standard error) |
|---|---|
| pegsim vs no search | +3.7 ± 0.8 |
| exact 1-tile | +0.7 |
| bigger pegsim budget | +0.0 ± 0.7 |
| late search at bag 8–20 | +1.9 ± 1.4 (not significant) |

**Why the full games disagree:** in the 1,000-game matches, pegsim on top of the 1-tile search
scored −1.6 points, within noise (about ±3). The pre-endgame is a small share of each game, and
1,000 games can't resolve a 1–2 point effect.

### Fine-tune on search moves (from iteration 50)

The network was trained on pegsim-chosen moves for 30 iterations. Network-only results against
Quackle championship, 600 games each: 44.6, 43.2, 48.7, 45.3, 43.3, 42.3 at iterations 5–30.
Pooled: **44.6% over 3,600 games**, at most a 2-point gain and not significant.

### Bigger network + opponent-luck targets ("corvid2", trained from scratch)

Same recipe as Corvid, with two changes: a 96 x 8 ResNet (1.89M parameters, 8x Corvid) and an
opponent-luck control variate in the Q target (adds 100 x the opponent's draw luck on the next
turn; cuts target variance 41% at lambda 0.7). 16 self-play workers, 100 iterations.

- Network only vs Quackle championship, 600 games per checkpoint: 43-48% from iteration 5 on;
  iterations 15-95 pooled **45.9% (n = 10,200)** vs 43.1% for Corvid iteration 50. Plateau from
  about iteration 15: faster learning, at most ~2-3 points higher.
- Finals with iteration 100 (chosen in advance), moves by spread + 1-tile solver, same deals as Corvid's:

| Opponent | corvid2 it100 | Corvid it50 |
|---|---|---|
| Quackle championship, 1,000 games | 43.4% [40.4, 46.5], -5.1 | 49.1% [46.1, 52.2], +7.0 |
| MAGPIE 10 s/move, 400 games | 36.2% [31.7, 41.1], -27.3 | 37.6% [33.0, 42.5], -21.3 |

The 8x larger network did not close the gap. Without the 1-tile solver, on the same 1,000 deals,
corvid2 iteration 100 scored **45.0% [41.9, 48.0], -3.9**, so the solver gave corvid2 nothing (-1.6,
within noise). Corvid's 43.1% -> 49.1% jump with the same solver was therefore mostly noise; the
paired-position tests below put the solver's true value near +0.7 points.

### Late-game search, paired positions (2026-12-06, Corvid iteration 50, vs Quackle championship)

Each position is replayed once per arm and finished against the championship player, so the
differences measure the search alone. Script `runs/step123.sh`, results in the pegsim worktree,
`runs/step123/`.

**Endgame (bag empty, Corvid to move), 2,000 positions.** Current playout (worse of the
opponent's 2 best replies): 50.1%, +1.6 points.

| Endgame method | Win gain (± SE) | Margin gain | Corvid s/position |
|---|---|---|---|
| C++ solver, default budget (width 12, depth 6, 20k nodes) | +0.2 ± 0.3 | +0.7 ± 0.2 | 0.1 |
| C++ solver, big budget (width 40, depth 12, 400k nodes) | **+0.7 ± 0.3** | **+1.5 ± 0.2** | 1.8 |

**Pre-endgame (1-4 tiles in the bag), 1,229 positions.** No search: 44.7%, -13.5 points.

| Search | Win gain (± SE) | Margin gain | Corvid s/position |
|---|---|---|---|
| exact 1-tile solver | +0.7 ± 0.3 (bag 1: +1.6 ± 0.9) | +1.4 ± 0.3 | 1.8 |
| exact 1-tile + endgame solver (default) | +0.3 ± 0.4 | +1.1 ± 0.3 | 0.6 |
| exact 1- and 2-tile + endgame solver | +1.2 ± 0.5 | +1.9 ± 0.4 | 6.0 |
| pegsim at bag <= 4 + endgame solver | **+2.6 ± 0.6** (bag 2-4: +3.0 ± 0.8) | **+4.2 ± 0.7** | 10.6 |

Reading: late-game search is worth a few points, not the whole gap. Simulation to the end
(pegsim) beats exact enumeration of the bag at 2 tiles, and the big-budget endgame solver adds a
small, reliable gain. Together they are worth roughly +3-4 win points per game against the
championship player, which would put Corvid near 47%, but they cannot explain a 25-point-per-game
deficit to MAGPIE and Macondo's simming bot. An earlier full-game test of the default-budget solver
on a warm-start model (td4 iteration 85) also showed no gain (48.7% -> 46.9%).

### Learning curve

Against Quackle static (200 games per point), win rates rise from 45% at iteration 5 to about
50–55% from iteration 25 on. Against Quackle championship (100 games per point), they sit at
38–50%, mostly noise. Re-tested with 600 games each, checkpoints 50–100 all score 42–45%.
The run plateaued around iteration 25–50.

### Where it loses (phase analysis, iteration 25, 800 positions judged by rollouts)

About 55% of the measured deficit to Quackle championship comes from the pre-endgame (1–6 tiles
in the bag). The opening and middle game are about even.

### Style (800 positions, iterations 25 and 45)

Corvid more often takes points with an ugly leave where Quackle exchanges. Example: from opening
rack AAKOOQV it plays KAVA (22) and keeps OOQ; Quackle exchanges and keeps A.

---

## 13. Why TD(λ) worked here and AlphaZero-style search didn't

- **High-chance games favor TD learning of values,** as in TD-Gammon:
  - random draws give natural exploration
  - every game ends
  - the value function is smooth in the position
  - errors partly cancel when moves are compared in the same position
- **AlphaZero's PUCT with a small simulation budget can't improve the policy:**
  - Hundreds of candidate moves × large chance branching mean the search barely visits most
    moves, so its visit counts mostly copy the network's prior. This is the failure mode Gumbel
    MuZero identifies (Danihelka et al., 2022).
  - Chance nodes make the value estimates noisy.
  - Without luck adjustment, the value targets carry the full draw variance.
- **Q of each candidate move (an afterstate-style value) avoids search entirely** and makes
  comparing moves in the same position precise.

---

## 14. Likely questions and short answers

**Is the TD(λ) target off-policy because of ε-exploration?**
- Yes, slightly. Q_j is the value of the move actually played at *j*, which with probability 0.1
  (or in the first 8 plies) was a sampled move, not the greedy one. That makes these SARSA(λ)-style
  on-policy targets for the ε-soft policy.
- With ε = 0.1 the bias is small. It is the standard TD-Gammon-style compromise.

**Are there convergence guarantees?**
- No. This is nonlinear function approximation with bootstrapping, so classical TD convergence
  results don't apply.
- In practice it is stable: losses are flat, gradients are clipped, and win rates plateau without
  collapsing.

**Why predict spread rather than only win probability?**
- Spread is denser and lower-variance: every point counts, not just the sign.
- The win head is trained too, and from iteration 33 self-play chose by win probability converted
  to points. In evaluation, the spread rule did slightly better (finals stage 1 chose iteration 50
  by spread).

**Is the luck correction biased?**
- It is a control variate: zero mean if the re-draw distribution matches the real draw
  distribution. Ours re-draws from the true bag pool, the same distribution the real draw came
  from, so it is unbiased for the Q target in expectation.
- It uses 8 samples, so it is a noisy estimate of the mean, which slightly weakens the variance
  reduction but adds no bias.

**Why λ = 0.7?**
- It sits between TD(0)'s high bias and Monte Carlo's high variance; TD-Gammon used similar
  values.
- It was not swept systematically in this run, so present it as a reasonable default.

**How big is the effect of the belief filter?**
- With the uniform opponent model, little: it mostly tracks exchange information.
- Measured gains from proper opponent inference elsewhere: +5 points per game (Richards & Amir
  2007); +1.9 win-rate points in Macondo (2026). Ours is untested; it's a planned ablation.

**Is the model really tabula rasa?**
- The values and policy are learned only from self-play.
- The one piece of human knowledge is the 16-slot leave rule in the shortlist, which picks
  candidates but never chooses the move.
- The rules engine and the word list are, of course, given.

**How significant are the results?**
- 1,000 paired games → ±3 points of win rate (95%).
- 400 games → about ±5.
- 50 games → about ±13.
- The losses to the simming engines and MAGPIE are clearly significant. The 49% vs Quackle
  championship is "no different from even".

**Why is it weaker than Macondo's simming bot and MAGPIE?**
- Those engines simulate every move: many candidates × many rollouts, with exact late-game
  solvers.
- Corvid evaluates each move once with a 0.2M-parameter network.
- In backgammon, adding rollouts on top of a TD network removed 70–85% of its errors. The
  obvious next step is to use Corvid's network inside short simulations.

**How much compute did it take compared with the engines?**
- Training: about 35 GPU-hours to the best model, from scratch.
- Quackle's and MAGPIE's leave values come from millions to hundreds of millions of self-play
  games.
- At play time Corvid uses milliseconds per move with the network only. Quackle championship
  uses seconds per move; Macondo's simming bot used about 38 CPU-minutes per game in our matches.

**Did you use the opponent's actual rack anywhere?**
- **At play time:** never as an input, and not in any search. The endgame (bag empty) knows the
  opponent's rack exactly because it is fully determined by the unseen tiles.
- **During training:** only to compute the luck baseline's re-draw pool (section 8.2).

---

## 15. Corrections to earlier slides and notes

- **Parameter count:** 226,693 trained parameters, not 228,178. The larger number included
  1,485 stored non-trained values.
- **Games:** the full run is 300,000 games; the best model (iteration 50) saw 150,000.
- **Endgame:** the headline results used an *endgame playout* (each candidate, then the
  opponent's worse of 2 replies, then a network playout), not an exhaustive endgame solver.
  Footnotes that say "exact endgame solver" should say "endgame search". The *1-tile pre-endgame*
  does enumerate every possible last tile exactly.
- **Training time:** 50.4 h for 100 iterations, 34.9 h to iteration 50.

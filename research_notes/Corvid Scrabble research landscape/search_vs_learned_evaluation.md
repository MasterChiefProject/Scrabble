# Learned evaluation vs test-time search/simulation, and distilling search into networks (notes for Corvid)

Scope: (a) how test-time compute trades against model size and training compute in games; (b) how to make search improve a learned agent, and why naive distillation can fail; (c) learned values and policies inside Monte Carlo simulation; plus network-size evidence and compute-matched evaluation methods. Items marked **[verified]** were read in the primary source during this session. Items marked **[not re-verified]** come from the cited primary source but the specific number or detail was not re-read this session, so check it before quoting it in a paper.

---

## 1. Train-time vs test-time compute exchange rates (Jones 2021; Neumann & Gros; LLM test-time scaling)

### Takeaway
In AlphaZero-style agents, train-time and test-time compute trade off smoothly and log-linearly. In Hex, each extra 10x of training compute removes about 15x of test-time search at equal Elo, down to a single-node search. Models that are larger than they need to be are more sample-efficient, but a fixed *inference* budget pushes the optimal size down, because small nets can afford orders of magnitude more search. The exchange rate depends on the game and has never been measured for a stochastic, imperfect-information game such as Scrabble.

### Cited Findings
- **Jones 2021, "Scaling Scaling Laws with Board Games" (Hex, AlphaZero) [verified]:** "for each additional 10× of train-time compute, about 15× of test-time compute can be eliminated, down to a floor of a single-node tree search." The fitted iso-Elo relation on 9x9 Hex is `log(test) = -1.2·log(train) + 0.004·elo + 29` (Fig. 9). Test-time compute is varied through the MCTS tree size; training and default evaluation both use 64-node trees. — [Jones 2021, arXiv:2104.03113](https://arxiv.org/abs/2104.03113)
- **Jones 2021 [verified]:** the compute-performance frontier rises at about 500 Elo per order of magnitude of compute. Equivalently, "you will need about 2× as much compute as your opponent to beat them 2/3 of the time." The minimum compute for perfect play grows 7x per board-size increment. — [Jones 2021](https://arxiv.org/abs/2104.03113)
- **Jones 2021, on why test-time compute is not "cheaper" [verified]:** "an optimization at test-time needs only optimise over one sample, while train-time compute meanwhile must optimise over the entire distribution of samples." Larger test-time trees "substantially improve the performance of an agent." Elo of a fixed snapshot is sigmoid in test-time compute (Fig. 8). — [Jones 2021](https://arxiv.org/abs/2104.03113)
- **Neumann & Gros 2022/ICLR 2023, "Scaling Laws for a Multi-Agent Reinforcement Learning Model" [verified]:** in AlphaZero on Connect Four and Pentago with MLP nets 4–256 wide, Bradley-Terry playing strength γ ∝ N^αN with αN = 0.88 (C4) and 0.87 (Pentago). Strength scales with compute as αC = 0.55 for both. Optimal size scales with compute as αC^opt = 0.62 / 0.63. Main results use a fixed 300 MCTS steps at train and test time. — [Neumann & Gros, arXiv:2210.00849](https://arxiv.org/abs/2210.00849)
- **Neumann & Gros [verified]:** AlphaGo Zero and AlphaZero "fall well below the optimal curve". If the law transferred, "a better Elo score could have been achieved with the same training time by training larger neural nets by up to two orders of magnitude." The authors caveat this (ResNets, much larger games), add that "a reason to favour smaller models is their lower inference-time compute cost", and find that "large AlphaZero models are more sample efficient." — [arXiv:2210.00849](https://arxiv.org/abs/2210.00849)
- **Neumann & Gros, Appendix B (inference-constrained scaling) [verified]:** converged Connect Four agents were matched under a fixed inference budget, scaling MCTS size inversely with forward-pass cost. Agents "steadily improve with size at smaller sizes for all amounts of available inference-time compute". Larger agents break off the trend at points that depend on the budget, and small agents get "up to two orders of magnitude more MCTS steps." They relate this to Jones's train/test power law. — [arXiv:2210.00849](https://arxiv.org/abs/2210.00849)
- **Neumann & Gros re-analysis of Jones [verified]:** Jones's Hex data imply a compute exponent αC ≈ 1.3. The "2x compute wins 2/3" toy model corresponds to αC = 1. — [arXiv:2210.00849](https://arxiv.org/abs/2210.00849)
- **LLM analogue, Snell et al. 2024 [verified, abstract]:** adaptive ("compute-optimal") allocation of test-time compute per prompt is more than 4x as efficient as best-of-N. In a FLOPs-matched comparison, a smaller model with test-time compute beats a 14x larger model, but only on problems where the small model already has a moderate success rate. — [Snell et al., arXiv:2408.03314](https://arxiv.org/abs/2408.03314)

### Inferences
- The Jones exchange rate suggests that matching an engine using 100 candidates × ~1000 rollouts per move, i.e. about 10^5 move-generation/evaluation steps, with a 1-forward-pass agent would take a very large training-compute multiplier. That holds if Scrabble behaves like Hex, and the exponent is not known for Scrabble. Corvid's −25 pts/game gap is plausibly a test-time-compute gap rather than a pure capacity gap.
- The Snell condition ("the small model already has moderate success") maps onto Scrabble well. Corvid's policy probably already ranks the best move in its top-k most of the time, so cheap selective search over its top-k could recover much of the gap. Hypothesis: a small number of simulations per candidate, restricted to Corvid's top 5–10 moves, may be far more compute-efficient than Macondo's top-100-by-static-equity sim.
- For a paper, the cleanest framing is an iso-Elo/iso-win-rate frontier in a (train compute, test compute per move) plane, as in Jones Fig. 9, with Corvid+k-sims curves against Macondo/MAGPIE time curves.

### Gaps
- No published train/test exchange rate exists for stochastic or imperfect-information games (backgammon, Scrabble, poker). Jones (Hex) and Neumann & Gros (C4, Pentago) are all deterministic and perfect-information.
- I did not find 2023–2026 papers that fit test-time scaling laws specifically for board-game agents beyond these two. A dedicated search is still needed.

---

## 2. Making search improve a learned agent (ExIt, AlphaZero, Gumbel, Reanalyse) and why naive distillation fails

### Takeaway
Search improves a learned agent most reliably when it is used iteratively: search generates targets, the net is retrained, and the improved net is used inside the next search (Expert Iteration / AlphaZero). One-shot fine-tuning on a fixed searcher's moves saturates. The targets should be policy-improvement distributions over all candidates, such as completed-Q Gumbel targets or soft visit targets, not argmax labels. Value targets can also be refreshed through reanalysis. Known failure modes are targets that do not guarantee improvement with few simulations, high-variance targets, mismatched state distributions, and student capacity limits. Even a 270M transformer distilled from Stockfish does not fully close the gap.

### Cited Findings
- **Expert Iteration (Anthony, Tian & Barber, NeurIPS 2017):** splits RL into planning (tree search, the "expert") and generalisation (the network, the "apprentice"). The apprentice imitates the expert, then improves the expert's search. In Hex, ExIt beat policy-gradient training with an 84.4% win rate at equal training time, and the final agent defeated MoHex 1.0. [verified via abstract/search] — [arXiv:1705.08439](https://arxiv.org/abs/1705.08439)
- **ExIt follow-up (Anthony et al. 2019, Policy Gradient Search):** an ExIt agent using Policy Gradient Search beat MoHex 2.0 in 9x9 Hex tabula rasa "without using explicit search trees" [verified via search snippet]. — [arXiv:1904.03646](https://arxiv.org/abs/1904.03646)
- **Gumbel AlphaZero/MuZero (Danihelka, Guez, Schrittwieser, Silver, ICLR 2022) [verified from paper text]:**
  - Failure mode: AlphaZero "can fail to improve its policy network, if not visiting all actions at the root." Visit-count targets give no improvement guarantee with few simulations. Example 1 shows best-of-top-n having lower value (0) than the policy's own value (0.2).
  - Fix: sample the top-m actions with the Gumbel-Top-k trick, then run **Sequential Halving** at the root, which targets simple regret. The final action is argmax g(a)+logits(a)+σ(q̂(a)), and the guarantee is E[q(A_{n+1})] ≥ E_{a~π}[q(a)].
  - Training target: π′ = softmax(logits + σ(completedQ)), where unvisited actions take the value estimate v_π, and the net is trained by KL over **all** actions. Here σ(q̂) = (c_visit + max_b N(b))·c_scale·q̂, with c_visit=50 and c_scale=1.0 for Go and chess.
  - Results: in 9x9 Go, "Gumbel MuZero learns reliably even with 2 simulations", while MuZero "fails to learn from 16 or less simulations". On Ms Pac-Man it learns with n=2, while MuZero fails at ≤4. Training-step speedup over MuZero with n=200 is 5.9x at n=32, 11.3x at n=16, 16.2x at n=8 and 24.3x at n=4.
  - Sources: [ICLR 2022 paper text](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/ICLR/2022/policy_improvement_by_planning_with_gumbel__15d5fc26.txt); [ICLR page](https://iclr.cc/virtual/2022/poster/6418)
- **MuZero Reanalyse / MuZero Unplugged (Schrittwieser et al. 2021) [verified, abstract]:** Reanalyse "uses model-based policy and value improvement" to compute fresh training targets for existing data, i.e. it re-runs search with the latest network on old positions. It works across data budgets differing by "several orders of magnitude", including fully offline RL, and set state of the art on RL Unplugged. — [arXiv:2104.06294](https://arxiv.org/abs/2104.06294)
- **Hamrick et al., ICLR 2021, "On the role of planning in model-based deep RL" (MuZero on control, Atari, 9x9 Go) [verified, abstract]:** planning is "most useful in the learning process", both for policy updates and for supplying a better data distribution. Shallow trees with simple Monte Carlo rollouts perform about as well as more complex planners except on the hardest reasoning tasks, and planning alone is not enough for strong generalisation. — [arXiv:2011.04021](https://arxiv.org/abs/2011.04021)
- **AlphaGo on distillation targets [verified]:** the SL (human-imitation) policy performed better *as a search prior* than the stronger RL policy, "presumably because humans select a diverse beam of promising moves, whereas RL optimizes for the single best move." The value net trained from RL-policy self-play was better as an evaluator. This is direct evidence that a sharpened, argmax-like policy is a worse candidate generator for search. — [Silver et al. 2016, Nature](https://www.cs.princeton.edu/courses/archive/spring16/cos598F/Google-go-nature16.pdf)
- **AlphaGo value-net data [verified]:** a value net trained on successive positions from the same games overfit, so they built 30M positions with each "sampled from a separate game", reaching train/test MSE of 0.226/0.234. This illustrates how correlated distillation data hurts value learning. — [Silver et al. 2016](https://www.cs.princeton.edu/courses/archive/spring16/cos598F/Google-go-nature16.pdf)
- **Ruoss et al. 2024, "Grandmaster-Level Chess Without Search" (DeepMind) [verified]:** supervised distillation of Stockfish 16 action values (10M games, 15B annotated data points) into transformers.

  | Agent | Tournament Elo | Lichess Elo vs bots | Puzzle acc. |
  |---|---|---|---|
  | 9M transformer | 2025 | 2054 | 88.9% |
  | 136M transformer | 2259 | 2156 | 94.5% |
  | 270M transformer | 2299 | 2299 | 95.4% |
  | AlphaZero policy net only | 1777 | | |
  | AlphaZero value net only | 1992 | | |
  | AlphaZero + 400 MCTS sims | 2470 | | |
  | Lc0 policy only | 2292 | | |
  | Lc0 value only | 2418 | | |
  | Lc0 + 400 sims | 2858 | | |
  | Stockfish 16 at 50 ms/move | 2711 | | |
  | Stockfish 16 at 1.5 s | 2935 | | |

  The 270M model's 2895 Lichess Elo is against humans only. The authors state that "perfect distillation is not yet achieved" and that the gap to Stockfish is not closed. They also report that it is unclear whether scaling would close the gap, that the models are slow and "would perform poorly in computer chess tournaments with compute limits", and that the agent is indecisive in won positions when several moves share the top value bin. — [Ruoss et al., arXiv:2402.04494](https://arxiv.org/abs/2402.04494) ([HTML](https://arxiv.org/html/2402.04494))
- **Chessformer (Monroe & Chalmers 2024) [verified, abstract]:** an architecture change (transformer with chess-specific position encodings) "significantly outperforms AlphaZero" in playing strength and puzzles with 8x less computation, and matches prior grandmaster-level transformer agents with 30x less computation. — [arXiv:2409.12272](https://arxiv.org/abs/2409.12272)
- **MCTS as regularized policy optimization (Grill et al., ICML 2020) [not re-verified]:** AlphaZero visit counts approximate the solution of a regularised policy-optimisation problem. With few simulations, visit counts are a poor approximation, so they propose using the exact regularised solution as the target. — [arXiv:2007.12509](https://arxiv.org/abs/2007.12509)
- **KataGo (Wu 2019) [verified, abstract]:** reports a 50x reduction in computation versus comparable methods, surpassing ELF's final model in 19 days on fewer than 30 GPUs. [not re-verified: the paper body introduces *playout cap randomization*, where only a fraction of moves get full-search policy targets and the rest get cheap searches used only for value/game generation, to decouple policy-target quality from game volume.] — [arXiv:1902.10565](https://arxiv.org/abs/1902.10565)

### Inferences (why Corvid's ≤2-point gain from fine-tuning on simulator moves is unsurprising, and what to try)
- **Argmax targets from a fixed simulator discard most of the signal.** The sim produces an equity or win% estimate for each of many candidates; training only on the chosen move is a one-hot target. Gumbel-style completed-Q soft targets (KL over all candidates, using sim win% differences) or value regression on per-candidate sim win% should carry much more information per position.
- **High-variance targets.** With ~1000 two-ply rollouts and many near-tied candidates, the sim argmax is noisy, so labels are partly noise. Training on sim win% (regression with known standard errors) or masking near-ties should help.
- **One-shot vs iterated.** ExIt and AlphaZero gains come from iterating, where the improved net generates better candidates and better rollout continuations for the next search. A single distillation round from a weaker, static-equity-driven simulator caps the student at that simulator. Hypothesis: use Corvid itself as the candidate generator and rollout policy in the simulator, distill, and repeat.
- **Distribution shift.** If the fine-tuning positions come from Corvid's own games but the sim's continuations use a different policy (static equity), the targets evaluate the wrong continuation policy. Reanalyse-style relabeling with the current net in the loop addresses this.
- **Capacity.** Ruoss shows a monotone Elo gain from 9M to 270M parameters when distilling a much stronger searcher. A 228k-parameter student may not be able to represent the sim's corrections. Neumann & Gros suggest test-time-unconstrained nets are typically undersized. A capacity ablation (e.g., 228k vs 2M vs 20M distilled on the same sim labels) would directly test this.
- **SL-vs-RL prior lesson.** For a policy that proposes candidates to a simulator, diversity matters more than sharpness. If Corvid's policy is sharpened by RL, it may be a worse candidate generator than a softer one.

### Gaps
- I found no published study of search distillation specifically in Scrabble or other stochastic word games.
- I did not read the full Expert Iteration paper for exact MoHex match numbers, or Grill et al. for numbers.

---

## 3. Learned value as leaf evaluator / rollout policy; Monte Carlo simulation machinery

### Takeaway
The best results in AlphaGo came from **mixing** a value net with fast rollouts (λ=0.5). With 5 s per move, rollouts alone (Elo 2416) actually beat the value net alone (2177), and the mix reached 2890. Truncated rollouts that end in a learned evaluation (TD-Gammon rollouts; Macondo's N-ply sims with leave-value tail) are the standard in stochastic games. For move selection among candidates, simple-regret allocation (Sequential Halving, statistical racing or pruning) with common random numbers is the main lever for doing the same quality at lower compute.

### Cited Findings
- **AlphaGo leaf evaluation [verified]:** V(s_L) = (1−λ)v_θ(s_L) + λ z_L. Extended Data Table 7 used 5 s/move on 48 CPUs and 8 GPUs, with BayesElo ratings:

  | Variant | Elo |
  |---|---|
  | Mixed (λ=0.5) + policy prior | 2890 |
  | Rollouts only (λ=1) + policy prior | 2416 |
  | Value net only (λ=0) + policy prior | 2177 |
  | Mixed, no policy net | 2077 |
  | Value only, no policy net | 1655 |
  | Rollouts only, no policy net | 1457 |
  | Policy net alone | 1517 |

  The mixed evaluation "performed best, winning ≥95% of games against other variants". The paper's explanation is that "the value network approximates the outcome of games played by the strong but impractically slow pρ, while the rollouts can precisely score and evaluate the outcome of games played by the weaker but faster rollout policy." Note: a secondary summary found in search quotes different numbers (2077/3062/3739); the primary table above is authoritative. — [Silver et al. 2016, Nature](https://www.cs.princeton.edu/courses/archive/spring16/cos598F/Google-go-nature16.pdf)
- **AlphaGo value vs rollouts accuracy [verified]:** the value net was "consistently more accurate" than Monte Carlo rollouts with the fast rollout policy. A single v_θ evaluation "approached the accuracy of Monte Carlo rollouts using the RL policy network pρ, but using 15,000 times less computation." The fast rollout policy took 2 μs per move at 24.2% accuracy, versus 3 ms for the policy net. — [Silver et al. 2016](https://www.cs.princeton.edu/courses/archive/spring16/cos598F/Google-go-nature16.pdf)
- **Later AlphaGo Zero / AlphaZero dropped rollouts entirely** in favour of the value net. [not re-verified this session] — [Silver et al. 2017, Nature](https://www.nature.com/articles/nature24270)
- **Tesauro & Galperin 1996, "On-line Policy Improvement using Monte-Carlo Search" (backgammon) [verified, abstract]:** for each candidate action, simulate forward with the base policy and pick the best. Base policies ranged from random up to TD-Gammon, and the method reduced base-player error rates "by up to about a factor of 5 or more." It is easily parallelised. [not re-verified: the paper also used truncated rollouts that stop after a few steps and use the net's evaluation.] This is the closest historical analogue to "learned agent + rollouts" in a stochastic game. — [NeurIPS 1996](https://proceedings.neurips.cc/paper/1996/hash/996009f2374006606f4c0b0fda878af1-Abstract.html); [arXiv:2501.05407](https://arxiv.org/abs/2501.05407)
- **Macondo simulation, from its "How it works" page [verified]:**
  - It generates all moves, sorts them by static equity, and sims roughly the top 15.
  - Lookahead is truncated at 2 plies by default. Each iteration gives the opponent a random rack and refills the player's rack randomly.
  - The leaf value is points + spread difference + difference in leave equity after N plies, so the tail is a static leave-value evaluator.
  - Values "converge after a few hundred iterations".
  - The 1-in-bag pre-endgame is solved exhaustively over about 8 unseen tiles, and the endgame uses full-width alpha-beta with iterative deepening and transposition tables.
  - The page does not say whether common random numbers are used across candidates.
  - — [Macondo docs](https://domino14.github.io/macondo/howitworks.html)
- **Macondo stopping rules [verified, package docs]:** the `montecarlo` package defines `StoppingCondition` values `StopNone`, `Stop95`, `Stop98` and `Stop99`, with constants `IterationsCutoff = 2000`, `PerPlyStopScaling = 625`, `SimilarPlaysIterationsCutoff = 750` and `StopConditionCheckInterval = 128` (v0.9.3). The docs do not define the statistical test. — [pkg.go.dev v0.7.1](https://beta.pkg.go.dev/github.com/domino14/macondo@v0.7.1/montecarlo); [v0.9.3](https://beta.pkg.go.dev/github.com/domino14/macondo@v0.9.3/montecarlo)
- **Woogles BestBot write-up (2025) [verified]:**
  - Midgame sim with at least 5 plies, which "testing found... performed best". Pre-endgames with 2–6 tiles in the bag look ahead to game end and use actual win%.
  - Candidates are pruned periodically with a **Welch's t-test** cutoff, which removes plays that cannot win, i.e. a racing/elimination rule.
  - Win% is modelled from score differential and tiles in the bag, fit on "many millions" of self-play games. Leave values cover all 1–6-tile leaves, learned from hundreds of millions of fast self-play games.
  - BestBot vs Quackle Championship Player is about 56–57%, derived from self-play with equivalent algorithms rather than a direct match.
  - MAGPIE, a C rewrite, is potentially 5–10x faster.
  - — [Woogles blog](https://blog.woogles.io/posts/2025-05-04-the-mathematics-and-algorithms-behind-bestbot)
- **Sequential Halving (Karnin, Koren & Somekh, ICML 2013) [not re-verified]:** a fixed-budget best-arm identification algorithm. It splits the budget over log2(K) rounds, samples surviving arms equally, and discards the worse half each round, with near-optimal simple-regret guarantees. It is used at the root by Gumbel AlphaZero (above). — [PMLR v28](https://proceedings.mlr.press/v28/karnin13.html)
- **Gumbel planning [verified]:** Sequential Halving at the root optimises *simple* regret, which is the correct objective for choosing one move to play, rather than UCB-style cumulative regret. — [Danihelka et al. text](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/ICLR/2022/policy_improvement_by_planning_with_gumbel__15d5fc26.txt)

### Inferences (hypotheses for Corvid matching simmers at lower compute)
1. **Value-cutoff rollouts.** Replace Macondo's 2-ply-plus-static-leave tail with 1–2 plies followed by Corvid's learned win% value. This is AlphaGo's mixing idea: λ-mix a short-rollout score with v(s). The AlphaGo table suggests the mix beats either component alone.
2. **Corvid as candidate generator.** Sim only Corvid's top-k moves (k≈8–16) instead of the top 100 by static equity. This follows the SL-prior lesson that a diverse but good prior matters.
3. **Corvid as rollout policy.** Corvid is cheap (228k params), so rollouts use a stronger continuation policy than greedy static equity. This follows Tesauro & Galperin and AlphaGo's slow-policy-vs-fast-rollout trade-off. Batched GPU inference across rollouts may be needed for this to be compute-competitive.
4. **Allocation.** Use Sequential Halving or Welch-test racing over candidates, with **common random numbers** (the same bag draws and opponent racks across all candidates within an iteration) to reduce variance of pairwise differences. BestBot already uses Welch pruning, so the paper should run CRN-on vs CRN-off ablations rather than claim novelty.
5. **Distill properly.** Use soft completed-Q targets over all simmed candidates plus value regression, iterated ExIt-style with Corvid inside the sim and reanalysis of old positions. Test capacity scaling at 228k, about 2M and about 20M parameters.

### Gaps
- No primary-source statement of whether Macondo/MAGPIE use common random numbers was found. Read `montecarlo` source in Macondo and MAGPIE.
- The exact statistical meaning of Stop95/98/99 is undocumented on the pages found. The Woogles post says only "Welch's t-test" without the threshold.
- Quantitative evidence for "value-cutoff rollouts" in stochastic games (e.g., GNU Backgammon truncated-rollout studies, Stochastic MuZero (Antonoglou et al., ICLR 2022) on backgammon) was not retrieved this session. These are worth adding because they are the closest stochastic-game analogues to Scrabble.

---

## 4. How big a network is needed: small nets + search vs big nets without search

### Takeaway
At fixed training data, larger nets help monotonically. Ruoss reaches +274 tournament Elo from 9M to 270M. But even 270M parameters with no search stays below Lc0 with 400 simulations (2299 vs 2858) and below Stockfish with 50 ms per move (2711). Search on top of a good net remains worth hundreds of Elo in chess. Inference-constrained results favour smaller nets with more search.

### Cited Findings
- **Ruoss et al. 2024 [verified]:** see the table in section 2. Search adds about 450–700 Elo over policy-only for the same network: AlphaZero goes from 1777 to 2470 and Lc0 from 2292 to 2858. The best no-search transformer (270M, 2299) roughly equals Lc0's *policy-only* net (2292) and is below Lc0's *value-only* greedy play (2418). — [arXiv:2402.04494](https://arxiv.org/abs/2402.04494)
- **Neumann & Gros [verified]:** with ample inference compute, smaller agents get up to 100x more MCTS steps and the size-scaling exponent shrinks. Larger agents break off the scaling trend earlier at small inference budgets. — [arXiv:2210.00849](https://arxiv.org/abs/2210.00849)
- **AlphaGo [verified]:** "larger networks achieve better accuracy but are slower to evaluate during search". The 2 μs linear rollout policy (24.2% accuracy) was still worth including via mixing. — [Silver et al. 2016](https://www.cs.princeton.edu/courses/archive/spring16/cos598F/Google-go-nature16.pdf)
- **Chessformer [verified, abstract]:** architecture changes gave 8–30x compute savings at equal strength, so network design can matter as much as size. — [arXiv:2409.12272](https://arxiv.org/abs/2409.12272)

### Inferences
- Corvid at 228k parameters is tiny next to every reference point (Ruoss's smallest model is 9M). It is plausible that Corvid is capacity-limited for absorbing sim corrections, but that it is an excellent, cheap *component* inside a simulator, as AlphaGo's fast rollout policy was.
- For Scrabble, the relevant question is net-forward cost relative to move generation (GADDAG/movegen). If Corvid's forward pass costs about as much as one movegen call, value-cutoff rollouts are nearly free.

### Gaps
- I did not retrieve the KataGo network-size docs or the Lc0 blog's Elo-vs-net-size-at-fixed-nodes/time data this session. Lc0 publishes such comparisons on its blog and in the GitHub discussions; recommend pulling them for the paper.

---

## 5. Compute-matched evaluation methodology

### Takeaway
Report Elo or win rate as a function of test-time compute (nodes, rollouts, wall-clock or FLOPs) for each agent, and compare along frontiers rather than single points. Hex, AlphaGo and Ruoss all provide templates. Use a common hardware and time budget and an anchored rating pool.

### Cited Findings
- **Jones 2021 [verified]:** measures compute in FLOPS-seconds for both training and test, fixes an anchor (MoHex perfect play = 0 Elo), fits frontiers over many training runs, and plots per-snapshot Elo vs test-time compute (sigmoid curves) plus iso-Elo train/test lines. — [arXiv:2104.03113](https://arxiv.org/abs/2104.03113)
- **Neumann & Gros [verified]:** enforce equal inference compute by scaling MCTS steps inversely to forward-pass cost, and anchor Elo with solver-based agents to avoid pool biases (Appendix C). — [arXiv:2210.00849](https://arxiv.org/abs/2210.00849)
- **AlphaGo [verified]:** all variants ran at 5 s per move on identical hardware, with BayesElo. — [Silver et al. 2016](https://www.cs.princeton.edu/courses/archive/spring16/cos598F/Google-go-nature16.pdf)
- **Ruoss [verified]:** caveats that baselines differ in inputs, training and search, and that Elo against bots differs from Elo against humans. They report Stockfish at two time controls (50 ms and 1.5 s) to show the time-scaling of the search engine. — [arXiv:2402.04494](https://arxiv.org/abs/2402.04494)
- **Snell 2024 [verified]:** FLOPs-matched comparisons of a small model plus test-time compute against a larger model, stratified by problem difficulty. — [arXiv:2408.03314](https://arxiv.org/abs/2408.03314)

### Inferences (proposed protocol for Corvid vs Macondo/MAGPIE)
- **Axis.** Use wall-clock per move on a single fixed CPU core, or a fixed core count, as the primary axis. Report rollouts/iterations and FLOPs as secondary axes. Sweep MAGPIE/Macondo time per move (e.g., 0.01, 0.1, 1, 10 s) and Corvid+k-sims variants over the same range to get two win-rate-vs-compute curves. The headline is the compute at which each curve crosses 50% against a fixed reference (Quackle Championship Player or HastyBot).
- **Variance control.** Scrabble outcomes are high-variance. Use duplicate/paired games with the same tile-bag seeds and seats swapped, report spread with confidence intervals, and use hundreds to thousands of game pairs per point. A 2–3% win-rate difference needs on the order of 10^3–10^4 games.
- **Training compute.** Report Corvid's training compute (self-play plus gradient FLOPs) next to the leave-value tables and win% models that the sim engines amortise from "hundreds of millions" of self-play games (Woogles). Those engines also contain learned, train-time-amortised components, so the comparison is not "learned vs non-learned".
- **Endgame and pre-endgame.** Hold these solvers fixed and identical across agents, or report them separately, so the comparison isolates midgame evaluation vs simulation.

### Gaps
- I found no published compute-matched Scrabble engine comparison. Strength figures between bots, such as BestBot vs Quackle at about 56–57%, are informal and derived from self-play.

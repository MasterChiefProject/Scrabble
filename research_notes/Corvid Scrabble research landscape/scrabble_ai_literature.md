# Scrabble AI literature and engine landscape (1980s–2026), positioned for Corvid

Research date: 2026-12-01. About 26 tool calls. Primary sources were preferred. Anything taken only from a search-engine summary, or recalled without a fetched source, is marked UNVERIFIED.

**Headline for positioning (read first):** Since 2025 the Macondo/Woogles team (César Del Solar) has had learned neural evaluators. In June 2025 there was a CNN. In Oct 2026 there was a 3.7M–9.6M-parameter **transformer** value net ("macondo-tf"). It was trained on tens of millions of HastyBot self-play games with final-result (WDL) targets and auxiliary heads, and it rescores the top-50 static candidates. It plays about as well as a 2-ply sim (57.65% vs HastyBot; 49.04% head-to-head vs 2-ply sim). In Apr–Jun 2026 Macondo also added **Bayesian opponent-rack inference** to simming (51.9% vs BestBot). So "a neural static evaluator that matches shallow simulation" and "opponent-rack inference in sims" are **not** novel by themselves. What remains open (see Inferences sections): (a) a net trained **from scratch by TD/RL self-play** with no static-engine data or leave tables, (b) a **compact** net (228k params vs 3.7M+), (c) a **particle-filter belief** used at decision time inside the agent, (d) a learned net **inside** late-game search, (e) rigorous, published evaluation against **multiple** engines (Quackle, Macondo static/sim, MAGPIE). No peer-reviewed deep-RL Scrabble paper with competitive results against Quackle/Macondo/MAGPIE was found.

---

## Q1. Maven (Brian Sheppard, AIJ 2002): move generation, leaves, simulation, B*, strength claims

### Takeaway
Maven set the template that every strong engine still follows. It generates all moves, ranks them statically by score plus a learned linear rack-leave value, re-ranks the top candidates by truncated (usually 2-ply) Monte Carlo simulation, and switches to dedicated search in the pre-endgame and endgame (B*). Sheppard said evaluation was "the only mistake that MAVEN ever makes" and predicted that no human would ever challenge it on equal terms.

### Cited Findings
- Paper: B. Sheppard, "World-championship-caliber Scrabble," *Artificial Intelligence* 134 (2002) 241–275 — [ScienceDirect PDF](https://www.sciencedirect.com/science/article/pii/S0004370201001667/pdf?md5=97f0572f154b560b8d92a43228aed071&pid=1-s2.0-S0004370201001667-main.pdf); [ACM DL](https://dl.acm.org/doi/10.1016/S0004-3702(01)00166-7); full-text mirror read: [readkong](https://www.readkong.com/page/world-championship-caliber-scrabble-6999486). The mirror cut off in Sec. 7.1, so Secs. 8–12, including the Sec. 10 experimental evidence vs humans, were NOT read.
- **Move generation.** It began with a 1983 bit-parallel generator and switched in 1988 to the Appel & Jacobson DAWG ("equally fast," simpler). The DAWG for 95k words is about 275 KB. Sheppard notes that Gordon's GADDAG is about 2x faster but bigger (2.5 MB vs 0.5 MB). A typical position has about 700 legal moves, and up to about 8,000 with two blanks — [Sheppard 2002 via readkong](https://www.readkong.com/page/world-championship-caliber-scrabble-6999486)
- **Rack-leave evaluation.** The function is linear over tile combinations (singles, duplicates, triples, QU), plus a vowel/consonant balance term, a U-with-Q-unseen term (Q without U costs about 12 points), a tile-turnover term, and a first-turn openness table. A 351-tile-pair model was tried and replaced by the simpler balance term — [Sheppard 2002](https://www.readkong.com/page/world-championship-caliber-scrabble-6999486)
- **How leaves were learned.** Parameters started at 0 and were fit from **self-play** game data (a day's games per iteration), converging after about 3 iterations. Least-squares is now preferred. **TD(0) was tried around 1990.** It learned values "compressed towards 0" that lost to the original parameters, which Sheppard attributes to exploration bias. Gordon's 1994 hill-climbing study matched Maven's parameters to within about 0.5 — [Sheppard 2002](https://www.readkong.com/page/world-championship-caliber-scrabble-6999486). (This is directly relevant to Corvid's TD(λ) claim, because an early TD attempt failed for Maven.)
- Richards & Amir describe Maven's leave values as computed offline by averaging, over thousands of games, the score difference between players holding a given leave — [Richards & Amir 2007](https://www.ijcai.org/Proceedings/07/Papers/239.pdf)
- **Simulation.** First used in 1987. The procedure samples an opponent rack consistent with the unseen tiles, plays the opponent's reply, draws for the mover, plays the mover's move, then adds leave value. "Two-ply is usually enough." The SD of a 2-move sequence is about 30 points, so about 1,800 iterations give about a 1-point SD. Four-ply roughly doubles variance and costs about 3x CPU. It was justified in the CACIQUE example, where 8H is best at 2-ply and 8B at 4+ ply — [Sheppard 2002](https://www.readkong.com/page/world-championship-caliber-scrabble-6999486)
- **Endgame.** It is perfect-information. Full-width alpha-beta was rejected (branching factor about 200, some lines need about 14 ply). Maven uses **B\*** (Berliner) with optimistic and pessimistic bounds and dynamic-programming rack-value tables for N=0..7 turns — [Sheppard 2002](https://www.readkong.com/page/world-championship-caliber-scrabble-6999486)
- **Pre-endgame.** Special handling starts at about 9 tiles in the bag (PEG-9). The oracle searches to game end rather than a fixed ply — [Sheppard 2002](https://www.readkong.com/page/world-championship-caliber-scrabble-6999486)
- **Strength claims.** Vocabulary is "the dominant determinant of skill." Evaluation is "the only mistake that MAVEN ever makes." Simulation "provides the deepest insight into Scrabble positions." "A program that plays almost perfectly is technically feasible." "No human will ever challenge MAVEN on equal terms." Humans "miss a bingo in 10 to 20 percent of the cases." In 1986 Maven went 8–2 in a tournament field. An AAAI-98 exhibition game vs Adam Logan is shown — [Sheppard 2002](https://www.readkong.com/page/world-championship-caliber-scrabble-6999486)
- Maven does not use MCTS. Its search is shallow truncated Monte Carlo plus B* in endgames — [Wikipedia: Maven](https://en.wikipedia.org/wiki/Maven_(Scrabble)) (secondary)

### Inferences
- Maven's architecture (static equity → candidate shortlist → truncated rollout with a static policy for both sides → exact late-game search) is the direct ancestor of Quackle, Macondo, and MAGPIE. Corvid's "shortlist + learned value + late-game exact search" is the same macro-architecture with the static leave table and rollouts replaced by a learned net. The paper should frame it that way.
- Sheppard's failed TD(0) experiment is a useful historical foil for a successful TD(λ) result.

### Gaps
- Sec. 10 (Maven vs humans, quantified sim-vs-static gains) was not read. The full AIJ PDF should be pulled for exact numbers.
- Sheppard's PhD thesis ("Towards Perfect Play of Scrabble," Universiteit Maastricht, 2002) — UNVERIFIED (recalled, not fetched).

---

## Q2. Quackle (Jason Katz-Brown, John O'Laughlin; 2005/2006–)

### Takeaway
Quackle copies Maven's architecture. It uses superleaves (a value for every 1–6 tile leave, fit from self-play) and a Championship Player that simulates among top static-equity candidates. Inference is partial: the user can specify part of the opponent's rack. Its leave values have since been beaten by Macondo/MAGPIE leaves by a "small but statistically significant" margin.

### Cited Findings
- Open-source release (0.9) on 2 Mar 2006. Version 0.94 (16 Nov 2006) added simulations with estimated win%, "win-percentage-maximizing computer players," an "experimental preendgame solver for one- and two-in-the-bag," and "improved leave values." Version 0.96 (Jul 2008) added opponent-rack specification during simulation. Version 1.0.4 (Jul 2019) made sims multi-threaded. On 19 Nov 2006 Quackle beat former World Champion David Boys 3–2 — [Quackle page, MIT](https://people.csail.mit.edu/jasonkb/quackle/)
- Quackle's agent "has the same basic architecture as Maven." It ranks candidates statically, then simulates. In sims it draws the opponent's rack uniformly at random from unseen tiles — [Richards & Amir 2007](https://www.ijcai.org/Proceedings/07/Papers/239.pdf)
- Championship Player "can only permute between the top 50 plays in equity." It averages both sides' accumulated scores plus leaves over the sim, and it reports accurate win% when 2 or fewer tiles remain in the bag after the play — [Breaking the Game](https://www.breakingthegame.net/computers4); search snippet. The page says Quackle's endgame solver gets about 98% of endgames right — [Breaking the Game](https://www.breakingthegame.net/computers4)
- Superleaves: a value for every possible 1–6 tile leave, determined from "many millions of games" of self-play per one source and "hundreds of thousands" per another. The figures conflict — search summary of [Heuri paper, UPC](https://upcommons.upc.edu/server/api/core/bitstreams/0b2684a7-a1da-4e17-a795-43da2f8e5f47/content) and others; UNVERIFIED.
- O'Laughlin's 2006 Quackle leave values were beaten by new Macondo-generated leaves by "a small but statistically significant advantage" over millions of simulated games — [Collins Coalition, "Introducing Magpie"](https://www.cocoscrabble.org/news/introducing-magpie)
- Heuri (UPC, Alejandro González Romero et al.) is a probability-based heuristic engine. A search summary claims a std-dev-based post-sim heuristic beat Quackle's Championship Player in about 62–70% of 250 games — [UPC Heuri](https://upcommons.upc.edu/entities/publication/084a9c2a-92ba-4641-b943-02f13f672a42); UNVERIFIED (small sample, not read in full)

### Inferences
- Quackle is a weak-to-mid baseline by 2026 standards: older leaves, uniform opponent racks by default, and a top-50 candidate cap. Corvid's ~49% against Championship Player (20 s sims) is respectable, but reviewers will regard Macondo/MAGPIE simming as the real bar.

### Gaps
- No primary documentation found on exactly how superleaves were fit (regression vs iterative averaging, number of iterations), on default sim plies, or on the SmartBogowin/"Championship Player" time-based stopping rule. The best bet is the Quackle source (`quackle/quackle` on GitHub, files such as `sim.cpp`, `bogowin`, `strategy/`) and the old Yahoo group.

---

## Q3. Macondo, MAGPIE, wolges, and the Woogles ecosystem (2019–2026)

### Takeaway
Macondo (Go; César Del Solar) and MAGPIE (C; Josh Castellano with John O'Laughlin; Andy Kurnia contributions) are the current state of the art. They use multi-ply sims with best-arm-identification stopping, inference-weighted opponent racks, exhaustive PEG solvers (1–6 in bag), multithreaded alpha-beta endgames, and self-play-generated leaves (MAGPIE adds a "census" method and blending). Crucially, Macondo now ships transformer value nets trained on self-play data, plus Bayesian rack inference.

### Cited Findings
**Macondo (domino14/macondo)**
- Macondo describes itself as "A crossword board game solver. It may be the best one in the world (so far)." Manual: https://domino14.github.io/macondo — [GitHub README](https://github.com/domino14/macondo)
- It is "a child of the Brian Sheppard / Maven method." It uses GADDAG move generation and a "Truncated Monte Carlo tree search" with **2-ply default lookahead** (in the older how-it-works doc). The top ~15 static moves are simmed, and the opponent gets a **random rack**. "After a few hundred iterations, values begin to converge" — [How Macondo works](https://domino14.github.io/macondo/howitworks.html)
- **Leaves (Macondo).** "Exhaustive leaves" by Jesse (Day), made by "having the app play itself a few million times, using new values, and repeating a few times." The author notes "good values are not good enough and bad values are not bad enough, especially for longer leaves," and that 100M+ games may be needed — [How Macondo works](https://domino14.github.io/macondo/howitworks.html). New leaves by Castellano, Del Solar, and Jesse Day — [Collins Coalition](https://www.cocoscrabble.org/news/introducing-magpie)
- **Endgame.** Not B* (the author found Maven's details unclear). It uses exhaustive minimax + alpha-beta, iterative deepening, a transposition table, aspiration windows, about 30 replies/node with ordering heuristics, and multithreading. "Assumes optimal play on both sides." Some endgames take hours — [How Macondo works](https://domino14.github.io/macondo/howitworks.html); [Macondo home](https://domino14.github.io/macondo); blog "Exhaustively solving Scrabble endgames using chess programming techniques" (2023-06-14) — [cesardelsolar.com](https://www.cesardelsolar.com/posts/2023-06-14-scrabble-endgames-chess-techniques/) (listed, not read)
- **Pre-endgame (PEG).** It exhaustively solves up to 6 in the bag, enumerating ordered draw permutations. The default is "guaranteed wins" mode: opponent replies are pessimistic (opponent effectively sees everything). Nested solves are capped at depth 1. Timings: a 4-in-bag play at 4 plies took about 11 min, at 6 plies about 3 h. A 3-in-bag nested solve took about 2 h 48 m on 16 cores — [Macondo PEG manual](https://domino14.github.io/macondo/manual/preendgame.html)
- **Bots.** HastyBot is static (score+leave), the most-played bot on Woogles. BestBot is a simming bot on Woogles. BestBot beats HastyBot about 59–60% — [Del Solar 2025 CNN post](https://www.cesardelsolar.com/posts/2025-06-21-nn-scrabble/). Per an informed commenter, the Woogles analyzer/BestBot runs the endgame at 0 in bag, PEG at 1, and a **5-ply sim** otherwise, and stops sims after **2 plies when more than 14 tiles are unseen**, using a win% table indexed by spread and unseen count — [apriiori, "Scrabble engine flaws II," 2026-09-27](https://apriiori.com/posts/2026-09-27-scrabble-engine-flaws-ii/) (secondary/blog; treat as informed but unverified)

**Macondo neural nets (crucial prior work for Corvid)**
- **CNN static evaluator (Jun 2025).** 85×15×15 input planes (letters, blanks, cross-sets, bonus squares, opponent's last play, candidate play) plus 76 scalars. Trunk: 6 AlphaGo-Zero-style residual blocks at width 64, then GAP, then an FC head with tanh. About 1.7M params. Trained on HastyBot-vs-HastyBot autoplay (about 1,000 games/s generation; 7.5M games). Best target is the **final game result** (50-ply horizon). Spread after 5 turns was too noisy, and a Bogowin target lost (46.75%). It rescores HastyBot's top 15 moves. Best result: **51.7% vs HastyBot** (255,626 games). Future work listed: put it into BestBot rollouts, train on BestBot self-play — [Del Solar, "Beyond Leave Tables," 2025-06-21](https://www.cesardelsolar.com/posts/2025-06-21-nn-scrabble/)
- **Transformer static evaluator (Oct 2026), "macondo-tf".** 8 layers, width 192, 6 heads, **~3.7M params**. The README also lists 12-layer width-256 9.6M-param nets. It has 254 tokens: CLS, 225 squares, 27 tile-type tokens (count held and draw probability), and 1 game state. The model never sees the dictionary. Targets: WDL cross-entropy on the final result, plus auxiliary heads (spread change, opponent bingo next turn, opponent next score) and **spatial heads** predicting where the next moves place tiles (the largest single gain). It rescores the top 50 static-equity candidates. Win rates vs HastyBot over 100k game pairs: single-head 52.33%, aux heads 53.19%, spatial heads 57.17%, final **57.65% ± 0.18**. Per-move cost is about 6 ms on GPU — [Del Solar, "From 52% to 58%," 2026-10-18](https://www.cesardelsolar.com/posts/2026-10-18-transformer-scrabble/); [Macondo README](https://raw.githubusercontent.com/domino14/macondo/master/README.md)
- **"Plays like a 2-ply sim."** Against HastyBot (1,250 pairs each), 2-ply sim with 100 candidates scored 58.62% (about 10 s/move CPU). Deeper sims: 3-ply 60.10%, 4-ply 60.04%, 5-ply **62.80%** (about 65 s), 6-ply 62.32%. FastMlBot+macondo-tf vs 2-ply sim head-to-head: **49.04% ± 1.56** (a tie). So the net is still about 5 points below a 5-ply sim vs HastyBot — [Del Solar 2026-10-18](https://www.cesardelsolar.com/posts/2026-10-18-transformer-scrabble/)
- **Late-game weakness.** With 9–29 tiles unseen the net loses 1.32 win-% points per move, vs 0.09 on the opening move. Planned fix: "hand those positions to search" — [Del Solar 2026-10-18](https://www.cesardelsolar.com/posts/2026-10-18-transformer-scrabble/)
- **What failed.** Rollout labels (52.03%; random opponent racks made labels optimistic). Sim distillation (56.97–57.52%, no gain). Doubling data from 27M to 54M games (no gain). **Training from scratch on self-play: 54.45%** (vs 57.65% from HastyBot data). Top-100 candidates instead of top-50 (no gain). NNUE was never built ("poor fit"). Self-play fine-tuning (3M own games mixed 50/50) scored 57.07% vs HastyBot but **beat macondo-tf head-to-head 50.37% ± 0.16**. The author concludes HastyBot matches measure exploitation of HastyBot, not general strength — [Del Solar 2026-10-18](https://www.cesardelsolar.com/posts/2026-10-18-transformer-scrabble/); [Macondo README](https://raw.githubusercontent.com/domino14/macondo/master/README.md)
- A commenter reports Del Solar's (no-sim) NN beats Macondo's static evaluator about 57.5%, "not much worse" than BestBot vs static — [apriiori 2026-09-27](https://apriiori.com/posts/2026-09-27-scrabble-engine-flaws-ii/)
- **Bayesian rack inference (Apr–Jun 2026; Macondo v0.13.0, merged 2026-04-25).** Posterior ∝ P(play|leave)·P(leave). The likelihood is a softmax (τ=0.05) over mini-sim win-probability log-odds of the opponent's legal moves. The prior is multivariate hypergeometric. It enumerates up to 750 leaves, otherwise importance-samples. It runs up to 20 s per move. A sigmoid gate mixes inferred and uniform racks in the sim. `SIMMING_INFER_BOT` vs BestBot: **51.9% ± 0.77%** (10k+ games). An oracle knowing the opponent's leave scored 53.3% (NWL23). A full-rack oracle (CSW24) scored about 62%. Stated limitation: **no sequential inference**, since each turn restarts from the flat bag prior — [Del Solar, "Bayesian Rack Inference in Macondo"](https://www.cesardelsolar.com/posts/2026-04-26-bayesian-inference-scrabble/)
- The older static inference checked whether the played move appeared in the top equity-ranked list. It "misses setup plays" — [Del Solar, Bayesian inference post](https://www.cesardelsolar.com/posts/2026-04-26-bayesian-inference-scrabble/)

**MAGPIE (jvc56/MAGPIE)**
- MAGPIE is a C engine started in 2023 by Josh Castellano as a rewrite of Macondo. Primary authors are John O'Laughlin and Josh Castellano. Andy Kurnia contributed optimizations and data formats (wolges). In equal-sim tests over 12 positions it ran about **4x faster than Macondo and about 30x faster than Quackle**. It uses distributed testing at birdtest.org (modeled on Fishtest) — [Collins Coalition, "Introducing Magpie"](https://www.cocoscrabble.org/news/introducing-magpie)
- **Sim.** Default `-plies 5`. Iterations go to plays still in contention. Stopping is by time limit (60 s default), iterations, or a confidence `-scondition`. It cites best-arm-identification work (Jourdan et al., ALT 2023; You et al., COLT 2023 top-two sampling). `-sinfer true` (default) draws opponent racks from inference — [MAGPIE README](https://github.com/jvc56/MAGPIE)
- **Inference.** Finds every rack for which the opponent's last play was within `-imargin` (5 points by default) of their best — [MAGPIE README](https://github.com/jvc56/MAGPIE)
- **PEG.** 1–4 in bag (5–7 when every candidate leaves ≤4). The opponent is "pessimistic: … plays as if it could see your rack and the bag order." Default 3 plies. It uses a staged cascade 32/16/8/4/2 under time limits — [MAGPIE README](https://github.com/jvc56/MAGPIE)
- **Endgame.** Default 6 plies, multithreaded ABDADA, Zobrist transposition table — [MAGPIE README](https://github.com/jvc56/MAGPIE)
- **Leaves.** `leavegen` derives leaves over self-play generations ("days or weeks"). `census` values each leave exactly on many boards against the previous generation's leaves (credited to wolges' "leave census"). `leaveblend`: "The census is about as strong as leavegen alone; the blend of the two is stronger than either." Autoplay uses paired games with identical draws — [MAGPIE README](https://github.com/jvc56/MAGPIE)
- The MAGPIE README mentions no neural networks. However, Del Solar distilled a 6-layer 2.8M-param student "built for MAGPIE" (55.80% vs HastyBot) — [Del Solar 2026-10-18](https://www.cesardelsolar.com/posts/2026-10-18-transformer-scrabble/)

**wolges (Andy Kurnia)**
- wolges is a Rust library of "experiments to understand how to better play" OMGWords. It is the origin of the KWG (word graph) and KLV (leave) formats used by Macondo and MAGPIE. Macondo interfaces with wolges-awsm as a server — [wolges GitHub](https://github.com/andy-k/wolges); [Macondo README](https://github.com/domino14/macondo)

**Other 2025–2026 learning-based efforts (non-academic)**
- **Word Freak AI** (Joe Thorngren, MIT license, active since 2025). "Agent-0" uses pure self-play RL with a NN and a Rust GADDAG, about 11.4k games, and 51 neural features. v4 won 56% vs a greedy baseline. The site reports a "first match win against BestBot" (Apr 2026) and describes BestBot as "CNN + Monte Carlo search." Its leaderboard ratings (BestBot ~2431, Nigel Richards ~2200, Quackle ~2100, LLMs ~800) are the site's own unverified claims — [wordfreak.ai](https://wordfreak.ai/)
- WaddleWord (Rust+Tauri hobby analysis engine) has unverified benchmarks — [GitHub](https://github.com/danz-the-penguin/waddleword-next)

### Inferences
- **Novelty pressure.** A reviewer familiar with Woogles will know macondo-tf. Corvid must differ on things macondo-tf lacks. macondo-tf is **supervised on a static bot's games** (HastyBot), uses static candidate generation (top-50 by score+leave), **no RL**, **no belief state**, and **no net inside search**. Corvid is from-scratch TD(λ), has its own learned shortlist (presumably not leave-table-based; confirm), a particle-filter belief, and is 16x+ smaller. Del Solar's own "from scratch on self-play" attempt reached only 54.45% vs 57.65% from HastyBot data, so a strong from-scratch RL result is notable if Corvid really uses no engine data or leave tables.
- **Calibration of Corvid's numbers.** Corvid is about 50% vs Macondo static (≈HastyBot-class) and about 35–37% vs simming bots. macondo-tf is about 57.65% vs HastyBot and about 49% vs 2-ply sim. Corvid therefore appears **weaker than macondo-tf** in the static matchup, unless "Macondo static" differs from HastyBot. The paper should either run Corvid vs macondo-tf/FastMlBot directly (the models are public on Hugging Face per the README) or be careful not to claim state of the art.
- Gaps the current SOTA does not close: (1) sequential/particle-filter belief (Macondo restarts from a flat prior each turn); (2) the late-game NN weakness (9–29 unseen), which Corvid addresses with exact 1-tile PEG + MC PEG; (3) the static rollout policy inside sims (see Q6); (4) RL from the agent's own play rather than imitation of a static bot.

### Gaps
- Exact HastyBot definition and MAGPIE's leavegen algorithm (per-leave averaging vs regression) were not read from source.
- No published head-to-head numbers for MAGPIE vs Macondo sim, or Macondo sim vs Quackle Championship.
- Hugging Face model card URLs for macondo-tf were not located (search failed). The README says they are published there.
- Elise and Ortograf (other engines) were not researched. Elise is only mentioned in [apriiori](https://apriiori.com/posts/2026-09-27-scrabble-engine-flaws-ii/).

---

## Q4. Academic Scrabble AI (1988–2026)

### Takeaway
The academic literature is thin. It consists of move generation (Appel & Jacobson 1988; Gordon 1994), Maven (2002), opponent modeling (Richards & Amir 2007), and a handful of student theses/reports on learned evaluation (Agarwal 2019; Stanford AA228 2019; UPC Heuri). None reports a deep-RL agent competitive with Quackle/Macondo/MAGPIE. No peer-reviewed AlphaZero/MuZero/transformer Scrabble paper was found.

### Cited Findings
- Appel & Jacobson DAWG ("The world's fastest Scrabble program," CACM 1988) and Gordon's GADDAG (1994) are discussed as Maven's move-generation lineage. Gordon also ran a 1994 hill-climbing leave study — [Sheppard 2002](https://www.readkong.com/page/world-championship-caliber-scrabble-6999486). Full citations (CACM 31(5):572–578; Software—Practice & Experience 24(2):219–232) are recalled, UNVERIFIED.
- **Richards & Amir, "Opponent Modeling in Scrabble," IJCAI 2007.** Bayesian inference of the opponent's rack from their last play (opponent assumed to play Quackle's static top choice), used to bias simulation racks. They frame full Scrabble as an intractable POMDP. Over **630 games vs Quackle's Strong Player** the inference agent won 324–306, **+5.2 points/game**, p<0.045. For context: static leave eval beats greedy by about 47 pts/game, and Quackle's simming Strong Player beats the static player by about 30 pts/game — [IJCAI 2007 PDF](https://www.ijcai.org/Proceedings/07/Papers/239.pdf)
- **Agarwal, "Evaluation Function Approximation for Scrabble," arXiv:1901.08728 (Jan 2019, bachelor thesis).** Evolutionary algorithms and Bayesian optimization of feature-based eval were "not quite effective." A NN imitating Quackle sim rankings came next. The AlphaGo Zero approach was discussed but not done — [arXiv](https://arxiv.org/abs/1901.08728). The search summary claims the best variant reached about 44.1% vs a 43.8% baseline over 50k games — UNVERIFIED (from search summary, not read).
- **Bihan Jiang, "Learning a Reward Function for Scrabble Using Q-Learning,"** Stanford AA228 2019 report. It claims 88.7% over 1000 games vs a non-RL baseline (not Quackle) — [PDF](https://web.stanford.edu/class/aa228/reports/2019/final41.pdf) (via search summary)
- arXiv search for Scrabble + self-play deep RL found no dedicated paper — [arXiv search results](https://arxiv.org/pdf/1901.08728)
- **Heuri (UPC/TDX thesis)** is a probability-based heuristic engine claimed to perform at "championship level" — [UPC](https://upcommons.upc.edu/entities/publication/084a9c2a-92ba-4641-b943-02f13f672a42); [TDX thesis PDF](https://www.tdx.cat/bitstream/handle/10803/674192/TAGR1de1.pdf?sequence=1) (not read)
- An ICGA Journal article (icg220201) surfaced in a search about wolges, but the page was 403 and its topic is unconfirmed — [IOS Press](https://content.iospress.com/articles/icga-journal/icg220201)

### Inferences
- A peer-reviewed paper showing a from-scratch RL agent near parity with Quackle Championship and Macondo static, with honest gaps vs sim engines, would fill a real hole in the **academic** record. The engineering community (Woogles) is ahead of academia on learned evaluators, so the paper must cite its blog posts and READMEs.
- Richards & Amir's +5.2 pts/game from inference is a useful benchmark for estimating how much Corvid's particle filter is worth. An ablation (uniform vs inferred belief) would be directly comparable to their result and to Macondo's +1.9% win rate.

### Gaps
- Not searched: Ludii/OpenSpiel Scrabble implementations, Words With Friends industry papers, MuZero/Stochastic MuZero applied to Scrabble, or Google Scholar beyond arXiv. No evidence was found of any of them, but coverage is incomplete.
- Evolutionary/GA leave learning: only Agarwal 2019 and Gordon's hill-climbing (1994) were found.

---

## Q5. Measured strength gaps: sim vs static, engines vs humans

### Takeaway
Simulation is worth roughly +30 points/game over static play (Quackle era) and about 59–63% win rate vs a static bot (Macondo, 2–6 ply). Deeper sims help up to about 5 ply. Engines are widely believed to be at or above top-human level, but there is no rigorous large-sample human-vs-engine data.

### Cited Findings
- Quackle Strong Player (sim) beats the static player by about 30 pts/game. Static leave eval beats greedy by about 47 pts/game (2007) — [Richards & Amir](https://www.ijcai.org/Proceedings/07/Papers/239.pdf)
- BestBot (sim) beats HastyBot (static) about 59–60% — [Del Solar 2025](https://www.cesardelsolar.com/posts/2025-06-21-nn-scrabble/)
- Sim ply sweep vs HastyBot (1,250 pairs each, CI about ±1.6): 2-ply 58.62%, 3-ply 60.10%, 4-ply 60.04%, 5-ply 62.80%, 6-ply 62.32%. Per-move time ranges from about 10 s to 90 s — [Del Solar 2026-10-18](https://www.cesardelsolar.com/posts/2026-10-18-transformer-scrabble/)
- Inference in sims: +1.9 win-% vs BestBot. Leave oracle about +3.3%. Full-rack oracle about +12% (CSW24). Going first is worth 56–57% — [Del Solar 2026 inference post](https://www.cesardelsolar.com/posts/2026-04-26-bayesian-inference-scrabble/)
- **Humans.** Quackle beat David Boys 3–2 (2006) — [Quackle page](https://people.csail.mit.edu/jasonkb/quackle/). Richards & Amir (2007): "championship-level play is already dominated by computer agents" — [IJCAI 2007](https://www.ijcai.org/Proceedings/07/Papers/239.pdf). A 2026 blog calls the belief that Nigel Richards beats top engines "folklore," noting there are no large samples and Scrabble is luck-heavy — [apriiori, "Do humans have an edge over Scrabble engines?" 2026-09-25](https://aprilsr.substack.com/p/do-humans-have-an-edge-over-scrabble). Del Solar's essay "Scrabble is nowhere close to a solved game" exists, but the fetch returned 403 — [Medium](https://medium.com/@14domino/scrabble-is-nowhere-close-to-a-solved-game-6628ec9f5ab0)

### Inferences
- Corvid's −25 pts/game and 35–37% vs Macondo sim/MAGPIE is consistent with the known static→sim gap (about 30 pts/game, about 60% win rate). Corvid behaves like a strong static-class player, and the residual gap is roughly "what multi-ply simulation adds."
- Since macondo-tf matched 2-ply sim but not 5-ply, the community's current evidence says a pure value net plateaus around 2-ply-sim strength. Beating MAGPIE/Macondo sim likely requires search with the net (rollouts with a learned policy, or the net as the sim leaf evaluator).

### Gaps
- No published numbers for Quackle Championship vs Macondo sim vs MAGPIE head-to-head, and no human-vs-engine match statistics beyond anecdotes.

---

## Q6. Known weaknesses of simulation engines a learned approach could exploit

### Takeaway
Simulation engines model both themselves and the opponent as static score+leave players in rollouts. They use board-blind leave tables, crude win% tables (spread × unseen count), uniform or one-shot (non-sequential) opponent-rack models, and short horizons with high compute cost. Their PEG solvers assume an omniscient, pessimistic opponent.

### Cited Findings
- Rollouts use static evaluation (points + leave) for both players, so the sim "models its future self poorly, and potentially its opponent as well." The simulated future self keeps a fish only if the leave value favors it (e.g., kept BEZ 16% after a miss). The simulated opponent plays greedily by static equity and does not block fishes. A randomized top-2 variant is off by default — [apriiori 2026-09-27](https://apriiori.com/posts/2026-09-27-scrabble-engine-flaws-ii/); [apriiori 2026-09-25](https://aprilsr.substack.com/p/do-humans-have-an-edge-over-scrabble)
- Leave values are keyed only by the tiles kept and **ignore the board** — [apriiori 2026-09-27](https://apriiori.com/posts/2026-09-27-scrabble-engine-flaws-ii/)
- The win% table is indexed only by spread and unseen tiles. BestBot truncates to 2 plies when more than 14 tiles are unseen — [apriiori 2026-09-27](https://apriiori.com/posts/2026-09-27-scrabble-engine-flaws-ii/). Bogowin is "a rather poor approximation" — [Breaking the Game](https://www.breakingthegame.net/computers4)
- Uniform opponent racks by default in Quackle/older Macondo — [Richards & Amir](https://www.ijcai.org/Proceedings/07/Papers/239.pdf); [How Macondo works](https://domino14.github.io/macondo/howitworks.html). Macondo's inference restarts from a flat prior each turn (no sequential belief), and the simulated opponent never infers the engine's rack — [Del Solar inference post](https://www.cesardelsolar.com/posts/2026-04-26-bayesian-inference-scrabble/); [apriiori](https://apriiori.com/posts/2026-09-27-scrabble-engine-flaws-ii/)
- PEG pessimism: it "effectively assumes the opponent has implausibly much information" — [apriiori](https://apriiori.com/posts/2026-09-27-scrabble-engine-flaws-ii/). Both Macondo and MAGPIE default to pessimistic, omniscient opponent replies — [Macondo PEG](https://domino14.github.io/macondo/manual/preendgame.html); [MAGPIE README](https://github.com/jvc56/MAGPIE)
- Candidate caps: Quackle top-50 by static equity; Macondo about top-15 (old doc). Good moves outside the static shortlist are never simmed — [Breaking the Game](https://www.breakingthegame.net/computers4); [How Macondo works](https://domino14.github.io/macondo/howitworks.html)
- Closed boards: Macondo is "arguably weak" when behind on closed boards, hoping the opponent opens lanes — [apriiori 2026-09-25](https://aprilsr.substack.com/p/do-humans-have-an-edge-over-scrabble)
- Compute: a 5-ply sim takes about 65 s/move vs about 6 ms for a net — [Del Solar 2026-10-18](https://www.cesardelsolar.com/posts/2026-10-18-transformer-scrabble/). Endgames can take hours — [Macondo home](https://domino14.github.io/macondo)
- The community view is that these flaws "end up pretty much being good enough approximations in practice, most of the time." No decisive engine error has been demonstrated — [apriiori 2026-09-27](https://apriiori.com/posts/2026-09-27-scrabble-engine-flaws-ii/)

### Inferences
- The most promising Corvid directions are (1) using Corvid's learned Q/policy as the **rollout policy** and its value as the **leaf evaluator** in a 2–5 ply sim, replacing static score+leave; (2) **sequential** particle-filter beliefs, which Macondo lacks, with a non-uniform opponent model (Corvid currently uses a uniform one, which forfeits the +2–5 pts/game seen in the inference literature); (3) a learned-policy shortlist that recovers candidates outside the static top-N; (4) a non-pessimistic PEG using belief-weighted replies. Items (1)–(2) are also on Del Solar's stated roadmap ("put the net inside BestBot's simulations"), so there is a time-to-publication race.
- The failed AlphaZero-style MCTS is consistent with the field: no one has a working MCTS Scrabble engine. Stochastic draws plus hidden racks make tree reuse poor, and the successful search is flat MC over a shortlist. A short negative-result section would be informative.

### Gaps
- No quantified study isolates each flaw's cost (e.g., static rollout policy vs better rollout policy). Del Solar's sim-distillation and rollout-label failures are the nearest evidence.

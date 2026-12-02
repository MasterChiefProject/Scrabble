# Luck / Variance Reduction and Opponent (Rack) Modeling — relevance to Corvid (Scrabble)

Research date: 2026-12-01. About 17 tool calls. Some primary PDFs (MIVAT IJCAI'09, DIVAT ICGA J.) could not be fetched; their content below comes from the AIVAT paper's description of them and from search abstracts, as marked.

## Q1. Evaluation: variance-reduced / luck-adjusted scoring (DIVAT, MIVAT, AIVAT, backgammon luck, duplicate, CRN)

### Takeaway
The standard tool is a zero-mean control-variate correction at each chance node: E_outcomes[u] − u(observed). It stays unbiased for **any** value function u; a better u only gives more variance reduction. Poker (MIVAT/AIVAT) and backgammon ("luck adjustment", JellyFish/GNUBG) both use it. Reported reductions are large: AIVAT cut the SD by about 3x in HUNL (about 10x less data), and backgammon luck adjustment is reported to cut variance by "an order of magnitude or more" with a strong evaluator. For Scrabble, the only replication/duplicate-style work I found is Thomas (2011). I found no published luck-adjusted (AIVAT-style) Scrabble evaluator.

### Cited Findings
- **DIVAT** (Zinkevich, Bowling, Bard, Kan, Billings 2006) is the precursor. It needs a strategy for all players to produce value estimates through self-play — [AIVAT paper, ar5iv](https://ar5iv.arxiv.org/html/1612.06915); [DIVAT ICGA J. PDF](https://www.cs.ualberta.ca/~games/poker/publications/divat-icgaj.pdf)
- **MIVAT** (White & Bowling, IJCAI 2009) generalises DIVAT to arbitrary value functions defined after chance events. It uses control variates on chance events. It handles lucky or unlucky cards from the dealer but **not** luck from randomised player actions — [search summary of MIVAT paper](https://webdocs.cs.ualberta.ca/~whitem/details/details-09thesis-mivat.html) (primary PDF returned 404)
- The MIVAT chance correction term is E_a[u(a)] − u(o) for observed outcome o. It has expectation zero, so the estimator "remain[s] unbiased despite using an arbitrary value estimation function" — [AIVAT, Burch et al. AAAI 2018](https://ar5iv.arxiv.org/html/1612.06915)
- **AIVAT** (Burch, Schmid, Moravčík, Morrill, Bowling, AAAI 2018) adds control variates for the actions of players whose strategy is known. It also adds "imaginary observations": it averages over alternative private information the opponent could not tell apart, so the opponent's reach probabilities cancel out — [AAAI page](https://ojs.aaai.org/index.php/AAAI/article/view/11481); [ar5iv](https://ar5iv.arxiv.org/html/1612.06915)
- AIVAT numbers, HUNL (1M games):
  - Self-play: chips SD 25.96; MIVAT 21.29 (−18%); MIVAT+IO 16.07 (−38%); AIVAT 8.10 (−68.8%).
  - Dissimilar strategies: AIVAT −68.5%.
  - Leduc self-play, both strategies known: SD drops from 3.513 to 0.00377 (about −99.9%).
  - Summary: about 3x lower SD, so about 10x less data for the same significance.
  - [ar5iv](https://ar5iv.arxiv.org/html/1612.06915)
- In a man-machine HUNL match, AIVAT gave an 85% SD reduction, i.e. 44x fewer games. It enabled the first statistically significant AI win over pros in no-limit hold'em — [AAAI abstract / arXiv 1612.06915](https://www.arxiv.org/pdf/1612.06915)
- **Backgammon:** GNU Backgammon automatically applies variance reduction in rollouts when looking ahead at least 1 ply. It uses the equity difference from one ply to the next, and stratifies only the first 2 plies of a rollout — [GNUBG manual](https://www.gnu.org/software/gnubg/manual/html_node/Rollouts-in-GNU-Backgammon.html)
- JellyFish 2.0 popularised the technique. The idea is to "estimate the amount of luck each side has and factor that out," which makes short rollouts as accurate as much longer ones — [rec.games.backgammon thread](https://groups.google.com/g/rec.games.backgammon/c/SznD7q2Edhk/m/qScNdk3jFOYJ); [Montgomery, "Variance reduction", GammOnLine Feb 2000](https://bkgm.com/articles/GOL/Feb00/var.htm)
- On the bug-gnubg list, one participant argued that luck analysis "is exactly the same as variance reduction." Others noted that luck figures depend on GNU's own evaluation, so evaluator errors carry into the luck estimates. Variance reduction does not make rollouts correct; it only cuts the number of trials needed — [bug-gnubg 2003](https://mail.gnu.org/archive/html/bug-gnubg/2003-06/msg00182.html)
- PureTD (Strehl, arXiv 2608.15146, Nov 2026), Appendix G "Luck adjustment":
  - The game result is adjusted by subtracting, at each roll, the equity after the realized roll minus the average equity over all possible rolls.
  - The correction "has zero expectation, so the adjusted result remains unbiased even when the model's evaluations are imperfect."
  - "With a strong evaluator, variance can be reduced by an order of magnitude or more." No measured figure is given.
  - It is used **only for evaluation**. It cites Dahl 2001 (J. Oper. Res. Soc. 52(12):1402–1407, "Variance reduction for Markov chain processes using state space evaluation for control variates") and Montgomery 2000.
  - [arXiv html](https://arxiv.org/html/2608.15146)
- **Scrabble replication (duplicate-like):** Thomas (arXiv 1107.2456, 2011) found that tile order explains "as much variance as the different patterns of letters on the board." He proposes reusing the same tile sequence across matches; the abstract gives no numeric variance share — [arXiv](https://arxiv.org/abs/1107.2456)
- Richards & Amir compared agents with a random permutation test on per-game scores (p<0.045 at n=630). Paired designs were not used — [IJCAI 2007](https://ijcai.org/proceedings/2007/239)
- Macondo/BestBot use Welch's t-test cutoffs to prune candidate plays during simulation. The BestBot write-up does not mention common random numbers — [Woogles blog](https://blog.woogles.io/posts/2025-05-04-the-mathematics-and-algorithms-behind-bestbot)

### Inferences
- Corvid's seat-swapped paired seeds with CRN form a duplicate-style design (variance reduction by pairing). AIVAT-style luck adjustment is a separate, complementary step: it is an additive zero-mean correction at each draw. The two stack. An evaluation-time Scrabble "luck-adjusted spread/win" estimator would be: Σ over draws of [V(state after actual draw) − mean over all or resampled draws of V(state after draw)]. It is MIVAT applied to Scrabble, and it is unbiased for any V. Unbiasedness needs the expectation to be taken over the **true** draw distribution given the information the correction conditions on; for evaluation it is safest to condition on the full true state (true bag). Corvid's existing luck term could be reused directly at evaluation time.
- Scrabble's chance branching is huge (rack draws), so the expectation has to be sampled. AIVAT/MIVAT stay unbiased with a sampled expectation as long as the resamples are independent of the realized draw. The 8-sample mean adds a little variance but no bias.
- Paired comparisons: use the paired difference of seat-swapped game pairs with a t-test or bootstrap (as in AIVAT/GNUBG practice). Report SD reduction relative to raw spread or wins, as AIVAT does.

### Gaps
- MIVAT and DIVAT primary PDFs could not be fetched (404/redirect), so their exact numbers are not recorded here.
- No source found that reports a GNUBG/XG "luck rate" definition in numbers. XG documentation was not reached.
- No primary source found for duplicate poker or bridge variance figures, or for CRN as a named method in game-AI evaluation (beyond seat-swapping in Rebstock et al.; see Q4).
- No published luck-adjusted evaluation for Scrabble engines was found.

## Q2. Training: control variates / chance baselines in TD for stochastic games — is Corvid's luck-adjusted TD target novel?

### Takeaway
The math is not new. Subtracting [value with the realized chance outcome − mean value over resampled outcomes] is the MIVAT/backgammon "luck adjustment" control variate. In RL terms it is a sampled form of an expected (afterstate) Bellman backup / Expected-SARSA-style per-decision control variate. Using it **inside TD(λ) self-play training targets for a game with hidden-information draws** appears uncommon. My searches found no paper that does exactly this. The closest are exact-expectation targets in backgammon (PureTD) and per-decision control-variate TD in RL theory. Frame it as "applying the chance-node control variate (MIVAT/luck adjustment) to TD(λ) training targets," not as a new estimator.

### Cited Findings
- Per-decision control variates for multi-step TD (n-step Expected SARSA / Q(σ) family) gave lower variance and "considerably lower error" than n-step Expected SARSA in grid-world experiments — [arXiv 1807.01830](https://arxiv.org/html/1807.01830v1); thesis treatment: [De Asis MSc 2018](http://incompleteideas.net/papers/DeAsis-MSc-2018.pdf)
- Expected SARSA(λ) with control variate — [arXiv 1906.11058](https://arxiv.org/pdf/1906.11058)
- A 2026 analysis shows the asymptotic variance of TD is upper-bounded by MC. It frames the advantage function as a control variate (Direct Advantage Estimation as a regression-adjusted CV). It states that removing variance **from stochastic transitions** needs an extra term (B^π), and that it is open whether this can be estimated model-free — [arXiv 2606.20357](https://arxiv.org/html/2606.20357v1). Corvid has a simulator, so it can estimate this transition-luck term directly, which is the gap this paper identifies.
- PureTD (backgammon, 2026) trains with either sampled-Bellman targets from one dice roll, or exact-Bellman targets averaged over all 21 rolls. The exact average removes dice variance from the target. Luck adjustment is used only for evaluation — [arXiv 2608.15146](https://arxiv.org/html/2608.15146)
- Stochastic MuZero (Antonoglou et al., ICLR 2022) splits each transition into a deterministic state→afterstate step and a stochastic afterstate→state step with learned discrete chance codes (VQ-VAE, one-hot codebook). It matches or exceeds SOTA in 2048 and backgammon — [ICLR 2022](https://iclr.cc/virtual/2022/poster/6832); [mlanthology](https://mlanthology.org/iclr/2022/antonoglou2022iclr-planning)
- "GAE falls short in imperfect-information self-play" (2026) argues that GAE adds variance from sampled stochastic future actions. Its fix, "Q-boosting," takes policy expectations at each backup — the same "expect, don't sample" idea applied to actions — [arXiv 2605.19235](https://arxiv.org/html/2605.19235)
- VR-MCCFR uses baselines (control variates) at chance and opponent nodes in extensive-form games — [arXiv 1809.03057](https://arxiv.org/pdf/1809.03057)
- A NCSU thesis (Cloud, "Topics in Games and RL") resampled poker cards each epoch of training to reduce variance. It found card randomness had "surprisingly little influence" on per-hand outcomes — [NCSU repository](https://repository.lib.ncsu.edu/server/api/core/bitstreams/5bc70b49-8ff8-4f37-bef5-72f1fb8e85ec/content)
- Dahl (2001), control variates for Markov chain processes from state-space evaluation, is the general OR source for luck adjustment — cited in [PureTD App. G](https://arxiv.org/html/2608.15146)

### Inferences
- **Equivalence.** Let T be the TD target that passes through a draw node. Then T − L = T − V(best|actual) + mean_k V(best|rack_k). If T would bootstrap through V(best|actual), the result is a 9-point mix that tends toward a sampled **afterstate expected backup** (Expected SARSA over chance / Stochastic-MuZero afterstate value). Applied at every draw inside a λ-return, it is the per-decision chance control variate of 1807.01830, and MIVAT applied to returns. Candidate names: "chance-node control variate," "luck-adjusted (MIVAT-style) TD target," "sampled expected-afterstate backup."
- **Bias condition (important for Corvid).** The correction is unbiased only if E[L]=0 under the distribution the actual draw came from. The agent resamples from its **information set**: the unseen pool, which is bag plus opponent rack. The actual draw comes from the **true bag**. So E[L | true state] ≠ 0 in general, while E[L | agent's info] = 0. Value targets conditioned on the agent's information state are fine. But if any network input or critic uses true-state information (e.g., privileged critic, oracle evaluation), the correction biases it. Resampling from the true bag during training (the simulator knows it) would make L exactly zero-mean at the true state. Neither source discusses this; it is an inference to check.
- Using "best move value" for the draw outcome (rather than the agent's policy value after the draw) is fine for unbiasedness, since any function of the draw works. Variance reduction is best when it tracks the true continuation value.
- Variance gain grows with how much of the return variance comes from draws. Thomas 2011 (Q1) suggests tile order is a first-order variance source in Scrabble, so large gains are plausible. No number is available.

### Gaps
- No paper found that subtracts resampled-chance-outcome values from TD(λ) self-play targets in a board or tile game, including backgammon training. Two gaps remain: TD-Gammon-era training-time variance reduction was not searched exhaustively, and the conclusion "not known in this exact form" rests on about 3 targeted searches.
- PureTD's measured benefit of exact-Bellman vs sampled-Bellman targets was not extracted.

## Q3. Opponent rack inference / modeling in Scrabble — methods and measured gains

### Takeaway
Measured gains from rack inference in Scrabble are **small but real**: about +1–2 percentage points of win rate, or about +5 points per game. Even perfect knowledge of the opponent's *leave* is worth only about +3pp. Knowing the full rack is worth much more: +37 points per game, or about 62% wins. Both published inference systems use a softmax/argmax "opponent plays near-best" likelihood rather than a tile-preference model, and both apply it one turn at a time without a sequential posterior. Corvid's exact-hypergeometric RBPF carried across turns is more principled on the prior side. Its uniform play-likelihood forgoes the main signal the others use (the opponent's choice of play).

### Cited Findings
- **Richards & Amir, IJCAI 2007:**
  - Method: Bayesian inference over the opponent's **leave**. The prior is uniform draws from unseen tiles (as Quackle assumes). The likelihood is **binary**: 1 if the opponent's top static-evaluator move for (leave + played tiles) equals the observed play, else 0. The posterior biases opponent racks in Quackle-style simulation.
  - Results: full-knowledge agent vs Quackle 0.91 Strong Player, 127 games: 438 vs 401 (**+37/game**, p<1e-5). Inference agent vs Quackle, 630 games: 427 vs 422 (**+5.2/game**), wins 324–306 (**51.4%**), p<0.045.
  - Inference concentration example: the true leave rose from prior 0.003 to posterior 0.02; 27 of 372 leaves stayed nonzero; about 60% of the mass fell on about 10 leaves.
  - The paper's Table 1 contains a win-count inconsistency (148 wins in 127 games).
  - [IJCAI 2007 p.1482](https://ijcai.org/proceedings/2007/239)
- **Macondo v0.13.0 "SIMMING_INFER_BOT"** (blog post, 2026-04-26):
  - Prior: multivariate hypergeometric. Likelihood: softmax(τ) over log-odds of mini-simulated win probability for every opponent legal move, evaluated at the move actually played. Mini-sims use 200 iterations per candidate leave.
  - Exhaustive enumeration if ≤750 leaves, else importance sampling from the prior. Budget is 20 s per turn.
  - Confidence gate α = 0.95/(1+exp(−(N−10)/5)) mixes inferred racks with fully random racks.
  - **No sequential posterior across turns**: each turn restarts from the bag prior.
  - [Cesar's blog](https://cesars-blog.pages.dev/posts/2026-04-26-bayesian-inference-scrabble/) (secondary/author blog, not peer-reviewed)
- Macondo measured results, 10,000+ games per condition vs BestBot:
  - Inference, NWL23, τ=0.05: **51.9% ± 0.8%** (4.85σ). Other τ values (0.03–0.1) were not significant.
  - **Oracle knowing the opponent's leave: 53.3% ± 1% (NWL23), 52.8% (CSW24).**
  - Oracle knowing the full rack (CSW24): **~62%**.
  - Going-first advantage: about 56–57%. Mini-sim noise is about ±3.5pp per move.
  - John O'Laughlin (Quackle) independently replicated the oracle experiment.
  - [Cesar's blog](https://cesars-blog.pages.dev/posts/2026-04-26-bayesian-inference-scrabble/)
- The earlier Macondo inference engine (RangeFinder, `help infer`) is "fairly accurate for many cases" and detects setups, but is "not totally mathematically sound." Head-to-head vs BestBot showed **no edge either way**. There are plans to port it to MAGPIE — [Woogles BestBot blog](https://blog.woogles.io/posts/2025-05-04-the-mathematics-and-algorithms-behind-bestbot); [rangefinder pkg](https://beta.pkg.go.dev/github.com/domino14/macondo@v0.10.3/rangefinder)
- BestBot vs Quackle Championship Player: about 56–57% over hundreds of games. Leave values come from self-play of "hundreds of millions of games." Gilles's leave values beat BestBot's at about 50.3% — [Woogles](https://blog.woogles.io/posts/2025-05-04-the-mathematics-and-algorithms-behind-bestbot)
- Macondo's simulation follows Maven/Sheppard: the opponent's tiles are unknown, so they are generated for every simulation trial — [How Macondo works](https://domino14.github.io/macondo/howitworks.html)
- Ballard & Chow (2025) construct a tournament-plausible Scrabble position whose optimal strategy is mixed (1/3, 2/3) and includes a bluff. So pure "opponent plays best" likelihoods are not exact in principle — [arXiv 2509.10471](https://arxiv.org/abs/2509.10471)

### Inferences
- Rough ceiling for Corvid: perfect leave knowledge is worth about +3pp win rate vs a BestBot-class opponent. A good inference model captures about 60% of that (+1.9pp). With a uniform play-likelihood, Corvid's RBPF captures only the hypergeometric/bag-tracking part, which simulation engines already get by sampling uniformly from unseen tiles. So the filter as it stands probably adds little over a standard random-rack sim. Adding a play-conditioned likelihood (softmax over Corvid's own move values with a tuned temperature; Macondo found a narrow optimum at τ≈0.05 on log-odds) is the evidence-backed upgrade. The dropped "opponent keeps good tiles" likelihood is a cruder proxy for this.
- RBPF advantage: Corvid can carry the posterior **across turns**. Macondo does not (it lists this as future work), and Richards & Amir do not. This is a plausible differentiator, but it is untested anywhere.
- Statistical power: detecting +1–2pp needs about 10k games (Macondo used 10k+). Corvid's paired seeds/CRN, plus luck adjustment (Q1), should cut this substantially.
- **Style finding (taking points with ugly leaves where Quackle exchanges):** no source measured exploitation of opponent *style* in Scrabble. Leave quality is a static-equity tradeoff learned from self-play (BestBot/Gilles leave tables). Quackle's exchange preference likely reflects its leave table, not opponent modeling.

### Gaps
- No primary documentation found for Quackle's inference (Quackle sims appear to use uniform random opponent racks, per Richards & Amir) or for MAGPIE inference. MAGPIE was not covered by any fetched source.
- No measured gains from exploiting opponent **style** in Scrabble were found.
- The Macondo inference numbers come from a developer blog, not a paper; game counts and CIs are stated but not independently verified.

## Q4. Analogous games: inference of hidden cards and value of perfect information

### Takeaway
In trick-taking card games, inference gives large and robust gains in PIMC. Better inference beats simple inference by several tournament points per game, and no inference loses by a lot. Counterintuitively, **perfect information ("cheating") inference can be worse than imperfect inference** inside PIMC, because of strategy-fusion effects. In Hearthstone, card prediction is about 66% accurate for the top card, but no measured win-rate gain was found.

### Cited Findings
- Rebstock, Solinas, Buro, Sturtevant 2019, "Policy Based Inference in Trick-Taking Card Games" (Skat; 5,000 matches per pairing, seats/roles swapped within each match):
  - Policy inference (PI) vs no inference (NI), tournament points per game: +10.43 suit, +3.55 grand, +6.33 null.
  - PI vs Kermit's table inference: +5.13 / +3.12 / +2.37.
  - PI vs card-location inference (CLI): +2.32 / +0.64 (ns) / +1.57.
  - Most of the gain comes from defense. PI costs about 5x CLI compute.
  - **Cheating (true state) vs CLI: −3.25 suit, −8.49 grand, +9.82 null.** "Cheating inference performs worse than CLI in all but null games."
  - [arXiv 1905.10911](https://ar5iv.labs.arxiv.org/html/1905.10911)
- Buro et al. IJCAI 2009 introduced inference-biased world sampling in Skat PIMC and reached human-expert level — [IJCAI 2009](https://ijcai.org/proceedings/2009/236)
- Rebstock et al. AAAI 2019: learned inference used with PIMC gives a "substantial increase in cardplay strength" in Skat — [arXiv 1903.09604](https://ar5iv.arxiv.org/html/1903.09604)
- Furtak & Buro (IIMC) is cited as giving biased move values because the player leaks private information to playout adversaries — [via Rebstock 2019](https://ar5iv.labs.arxiv.org/html/1905.10911)
- Hearthstone (Bursztein 2014; 50k replays): predicting unplayed opponent cards was 66.3% correct for the top card and 44.1% for the second, and 23% across 10 cards. No win-rate gain was measured — [elie.net](https://elie.net/blog/hearthstone/predicting-hearthstone-opponent-deck-using-machine-learning/); survey: [The Many AI Challenges of Hearthstone](https://arxiv.org/pdf/1907.06562)

### Inferences
- The Skat "cheating is worse" result is the same pattern as Scrabble's "knowing the leave is only +3pp." The value of information depends on how well the downstream search exploits it, and determinized search (PIMC / Scrabble sim with sampled opponent racks) can overfit to sampled worlds. For Corvid, any inference gain should be measured end-to-end (win rate) and not only by rack-prediction accuracy.
- Skat gains are much larger than Scrabble's, probably because card games reveal far more about hidden hands through play constraints (following suit, bidding) than Scrabble plays do.

### Gaps
- Bridge (e.g., GIB/WBridge5 inference) gains were not searched, for lack of tool budget.
- No numeric TSSR (true-state sampling ratio) values; they appear only in a figure in Rebstock 2019.
- No sources on particle filters specifically in game AI were retrieved.

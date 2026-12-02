# Learning and Search in Games with Chance and Hidden Information: Lessons for Corvid (Scrabble)

Scope note: numbers marked "[verified]" were read from the primary source during this session. Items marked "[not re-verified]" come from well-known primary papers but I could not open the full text this session (OpenReview blocked automated fetches; the GNU Backgammon manual returned HTTP 429). The report writer should treat those as lower confidence.

## 1. Backgammon: TD-Gammon and successors. How they combined a learned evaluator with shallow search and rollouts, and why TD(λ) worked

### Takeaway
Backgammon programs never relied on deep tree search. The pattern was a TD-trained evaluator, then a selective 1–3-ply expectimax with candidate pruning, then (offline or for hard decisions) Monte Carlo rollouts that used the net itself as the rollout policy, often truncated and finished with the net's value estimate. Rollouts on top of the net removed about 70–85% of the net's per-move equity loss, and the larger the base net, the bigger the reduction. Corvid already has the TD part. The missing piece is this net-policy rollout layer, which is essentially what Macondo and MAGPIE "simming" does.

### Cited Findings
- TD-Gammon 1.0 lost 13 points over 51 games against Robertie, Magriel and Davis, about −0.25 ppg. Version 2.0 used a 2-ply search and lost 7 points in 38 games at the 1992 World Cup. Robertie estimated that 2.1 was "within a few hundredths of a point" of the best players. For comparison, the best earlier commercial program was about −0.66 ppg and BKG about −0.3 to −0.4 [verified] — [Tesauro 1995, "Temporal Difference Learning and TD-Gammon", CACM](https://bkgm.com/articles/tesauro/tdl.html)
- Tesauro's reasons TD self-play worked in backgammon [verified] — [Tesauro 1995](https://bkgm.com/articles/tesauro/tdl.html):
  - **Relative accuracy over absolute accuracy.** Absolute evaluation errors are large (often ≥0.1 point), but they are strongly correlated across similar candidate moves, so they cancel when moves are compared.
  - **Dice give exploration.** Random dice make training positions varied, while deterministic self-play can get stuck in narrow, flawed lines.
  - **Games always end.** Dice and forward-only checker movement make terminal states "attractors", so even random play finishes.
  - **The value function is smooth.** Win probability changes smoothly with small changes in the position.
  - **Linear concepts come first.** Ideas like "blots bad" and "points good" are learned early; context-dependent ones come later.
- Search depth by version: 1.0 used 1-ply, 2.0/2.1 used 2-ply, and 3.0/3.1 used 3-ply. Version 2.1 trained on 1.5M self-play games with 80 hidden units [secondary] — [Wikipedia: TD-Gammon](https://en.wikipedia.org/wiki/TD-Gammon). The second ply was searched only for candidates that ranked high after the first ply, and the selective search changed move selection only, never learning [secondary] — [U. Alberta notes](https://webdocs.cs.ualberta.ca/~jonathan/PREVIOUS/Grad/pena/node52.html)
- Rollouts play each candidate to the end thousands of times with different dice and pick the move with the best average. They cost "several CPU hours per move", and experts trusted them for checker play more than for cube decisions [verified] — [Tesauro 1995](https://bkgm.com/articles/tesauro/tdl.html)
- **Tesauro & Galperin (NIPS 1996), "On-line Policy Improvement using Monte-Carlo Search".** This is the key quantitative result for Corvid [verified] — [arXiv 2501.05407 (reposting of the NIPS'96 paper)](https://arxiv.org/html/2501.05407v1):
  - **Full rollouts with weak linear nets as the rollout policy**, measured against TD-Gammon 2.1 at 1-ply:
    - Lin-1 went from −0.52 to −0.01 ppg
    - Lin-2 went from −0.65 to −0.02 ppg
    - Lin-3 went from −0.32 to +0.04 ppg
  - **Equity loss per move on 800 test positions**, base net vs. with rollouts:
    - Random policy: 0.330 → 0.131 (2.5×)
    - Lin-1: 0.040 → 0.0124 (3.2×)
    - Lin-3: 0.0291 → 0.00749 (3.9×)
  - **Truncated rollouts with multilayer nets** (stop after a few steps and use the net's estimate at the cutoff):
    - 10 hidden units: 0.0152 → 0.00318 (4.8×, 11-step)
    - 80 hidden units: 0.0120 → 0.00181 (6.6×, 7-step, 65 s/move on 32 SP1 nodes)
  - For reference, TD-Gammon scores 0.0120 at 1-ply and 0.00843 at 2-ply on the same test set, so 2-ply alone removes about 30% of the loss and truncated rollouts remove about 85%.
  - The authors say rollouts can remove "potentially 80% or more" of the base player's equity loss. The reduction ratio "appears to increase" as the base player gets stronger.
  - Truncation gives "at least an order of magnitude speed-up" and also cuts variance, because there are fewer random steps and the cutoff returns a real-valued estimate instead of a win/loss.
  - Pruning candidates whose values fall outside a confidence bound cut the work from hundreds of thousands of trials per move to "several tens of thousands".
- GNUbg's "Grandmaster" setting is a 3-ply look-ahead over about 20 legal moves on average with 21 dice outcomes, searching several million positions per move [verified, as described by the Stochastic MuZero author] — [Schrittwieser blog, 2022](https://www.julian.ac/blog/2022/05/15/planning-in-stochastic-environments-with-a-learned-model)
- [not re-verified] GNU Backgammon and eXtreme Gammon do several things relevant here:
  - They use move filters, keeping the top N candidates at 0-ply and re-evaluating them at higher plies.
  - Rollouts can be truncated, can be played "at n-ply", and use quasi-random dice.
  - Neural-net-based variance reduction subtracts each roll's luck, measured as the evaluator's equity after the actual roll minus its average over all rolls. This is the same idea as Corvid's luck-adjusted targets.
  - The same luck measure is used for "luck-adjusted" match analysis.
  - Source: [GNU Backgammon manual](https://www.gnu.org/software/gnubg/manual/gnubg.html). The fetch failed with HTTP 429, so the exact text needs checking.

### Inferences
- Backgammon's search recipe already matches Scrabble simming: a static evaluator proposes candidates, the top-k are pruned, k candidates × N sampled futures are rolled out using the evaluator as the policy, the rollouts are truncated at a few plies and finished with the value net, and the move with the best mean wins.
  - Macondo and MAGPIE do this with a hand-tuned leave-value heuristic as the policy.
  - Corvid could do it with its own TD net as both policy and leaf evaluator, which is exactly the Tesauro–Galperin setup.
  - That paper's result that the gain ratio rises with base-policy strength suggests Corvid's net plus truncated rollouts should beat heuristic-policy simmers using the same compute.
- Tesauro's "relative accuracy" point bears directly on Scrabble. Simulation compares candidates on the *same* sampled draws (common random numbers), so correlated errors cancel. Corvid's search should use paired draws across candidates.
- Scrabble shares the conditions that made TD work in backgammon: heavy chance gives exploration, games always end, and the value (spread or win probability) is smooth. This explains why the TD agent learned well while the MCTS variant did not (see section 2).
- A 228k-parameter net is small next to TD-Gammon's roughly 198×80 nets in relative terms but large in absolute terms. In backgammon the search layer, not net size, closed the gap from about −0.25 ppg to near world-class.

### Gaps
- I did not obtain exact GNUbg 0-ply vs 2-ply vs rollout strength differences or the exact variance-reduction formula (the manual fetch failed).
- I found no published eXtreme Gammon technical description.

## 2. Chance-aware MCTS / MuZero variants (Stochastic MuZero, Gumbel MuZero, chance nodes, afterstates), and why AlphaZero-style MCTS is hard in high-chance games

### Takeaway
Plain AlphaZero/MuZero MCTS assumes deterministic transitions and visits root actions according to the prior. Stochastic MuZero adds afterstate (chance) nodes and matched or beat GNUbg in backgammon and the state of the art in 2048. Gumbel MuZero shows that AlphaZero's policy target fails to improve when the simulation budget cannot visit all root actions. Scrabble has a very large action set and very large chance branching, so a small-budget PUCT search hits both failure modes. That plausibly explains Corvid's 24–33% MCTS result.

### Cited Findings
- **Stochastic MuZero** [verified abstract] — [ICLR 2022 poster page](https://iclr.cc/virtual/2022/poster/6832):
  - It learns a stochastic model using afterstates, plans with a stochastic tree search, and "matched or exceeded the state of the art" on 2048 and backgammon while keeping MuZero's performance in Go.
  - Earlier MuZero was limited to deterministic models, which hurt performance in stochastic, partially observed or very large environments.
- Search tree structure [verified] — [Schrittwieser blog](https://www.julian.ac/blog/2022/05/15/planning-in-stochastic-environments-with-a-learned-model):
  - Decision nodes, which select actions by pUCT, alternate with chance nodes (afterstates).
  - At a chance node, outcomes are *sampled* from the learned Pr(c | afterstate).
  - In backgammon the afterstate is the board after a move but before the next dice roll.
  - Stochastic MuZero beat GNUbg Grandmaster "while using a much smaller search budget". The exact numbers are only in a figure.
  - It "strongly outperforms" ordinary MuZero in 2048.
- Chance outcomes are encoded with a VQ-VAE-style codebook of one-hot codes, trained from future observations [secondary] — [Synced summary](https://syncedreview.com/2022/07/21/deepmind-ucls-stochastic-muzero-achieves-sota-results-in-complex-stochastic-environments/)
- **Gumbel AlphaZero/MuZero** [abstract, verified via search snippet] — [ICLR 2022 poster](https://iclr.cc/virtual/2022/poster/6418):
  - "AlphaZero can fail to improve its policy network, if not visiting all actions at the root of a search tree."
  - The fix samples root actions without replacement (Gumbel-top-k) and uses Sequential Halving at the root to optimize simple regret.
  - It matches the state of the art in Go, chess and Atari and "significantly improve[s]" results with few simulations.
- [not re-verified] AlphaGo Zero's raw policy network was rated about Elo 3,055 against about 5,185 with full MCTS. That roughly 2,100 Elo is the canonical size of search-on-top-of-a-net gains in deterministic perfect-information games — [Silver et al. 2017, Nature](https://www.nature.com/articles/nature24270)

### Inferences
- **Probable causes of the AlphaZero failure in Corvid:**
  1. **Root under-exploration.** With hundreds to thousands of legal moves and a typical budget of 100–800 simulations, PUCT concentrates on a few prior-favoured moves. The visit-count target then mostly copies the prior, which is Gumbel MuZero's exact diagnosis.
  2. **Chance branching.** Each move is followed by a draw from the bag. Distinct 1–7-tile refills number in the hundreds or thousands, so a sampled chance node gives very noisy value backups, and deep trees spend simulations on single draw realizations.
  3. **Value targets.** A game-outcome target without luck adjustment has far more variance than Corvid's luck-adjusted TD(λ) targets.
  4. **Hidden opponent rack.** Searching from a determinized opponent rack leads to strategy fusion (section 3).
- **What a learned agent should use instead:**
  - A shallow, chance-aware search: depth-1 or 2 decision plies with *afterstate* evaluation (the board plus own leave after the move, before the draw), since this is where Corvid's value net is naturally defined.
  - Gumbel/Sequential-Halving root selection over the top-k moves from a fast prior. This is the bandit version of what Macondo's simmer does informally by pruning candidates as statistics accumulate.
  - Stratified or common-random-number sampling of draws rather than tree expansion over them.
- In practice Stochastic MuZero still benefited from a perfect, cheap simulator in backgammon. Scrabble has an exact simulator, so a learned dynamics model has no advantage. Use the real rules (AlphaZero-with-chance-nodes, also called "expectimax-AlphaZero").

### Gaps
- I could not retrieve Stochastic MuZero's exact backgammon win rates, simulation budgets or 2048 scores. OpenReview blocked the fetch and the paper may not be on arXiv.
- I found no published AlphaZero result specifically for Scrabble, and no direct analysis of AlphaZero failure in high-chance games beyond the Gumbel root-exploration argument and the deterministic-model limitation.

## 3. Imperfect-information methods (ReBeL, Student of Games, DeepStack, Pluribus, DeepNash, Suphx, Bridge/PIMC, Hanabi, Skat). Which matter when hidden information is modest but chance is large?

### Takeaway
Full game-theoretic machinery (CFR, public belief states) matters when private information drives strategic signaling or bluffing, as in poker and Stratego. Scrabble is the regime of Bridge, Skat and Mahjong: hidden information is mostly "nature-like", with weak signaling, few deliberate bluffs and high leaf correlation. In that regime Perfect Information Monte Carlo (PIMC: determinize with inferred beliefs, then evaluate) and policy-rollout simulation work well despite known theoretical flaws. The relevant lessons are Bayesian belief inference (Corvid's particle filter), sampling worlds from that belief, and search on top of a learned policy. CFR-style solving is not needed.

### Cited Findings
- **PIMC theory (Long, Sturtevant, Buro, Furtak, AAAI 2010).**
  - Three properties predict when PIMC is near-optimal despite strategy fusion and non-locality: leaf correlation, bias, and disambiguation factor.
  - When disambiguation, the rate at which hidden information is revealed, approaches 1, PIMC performance "drastically improves" because the game effectively becomes perfect-information.
  - [verified via search summary] — [AAAI page](https://ojs.aaai.org/index.php/AAAI/article/view/7562); [full PDF](https://cdn.aaai.org/ojs/7562/7562-13-11092-1-2-20201228.pdf); [Sturtevant lecture](https://www.cs.du.edu/~sturtevant/w13-games/Lecture10.pdf)
- [not re-verified] **Strategy fusion and non-locality** were defined in Frank & Basin's critique of determinized Bridge card play: a determinized search can wrongly choose different actions in worlds the player cannot tell apart — [Frank & Basin 1998, AIJ 100](https://doi.org/10.1016/S0004-3702(97)00082-9). Ginsberg's GIB nonetheless reached expert-level Bridge card play with PIMC — [Ginsberg 2001, JAIR](https://www.jair.org/index.php/jair/article/view/10275)
- [not re-verified] **Skat.** Kermit used PIMC plus learned state evaluation and inference over opponents' hidden cards, and played at expert level — [Buro, Long, Furtak, Sturtevant, IJCAI 2009](https://www.ijcai.org/Proceedings/09/Papers/402.pdf)
- **Suphx (Mahjong)**, from [Li et al. 2020, arXiv 2003.13590](https://arxiv.org/abs/2003.13590) [verified]:
  - The authors say MCTS "cannot be directly applied" because Mahjong's play order is not fixed and "it is hard to build a regular game tree".
  - Their substitute is parametric Monte-Carlo Policy Adaptation (pMCPA):
    - Sample opponents' hidden tiles and the wall from the unseen pool.
    - Roll out with the offline policy (100K trajectories in their test).
    - Fine-tune the policy by policy gradient on those rollouts for the current round, then reset afterwards.
  - The adapted RL-2 agent won 66% against its non-adapted self, tested on "hundreds of initial rounds".
  - pMCPA was *not* used in the deployed Tenhou bot because of time limits.
  - Suphx reached 10 dan record rank and 8.74 stable rank on Tenhou after 5,000+ games, about 2 dan better in stable rank than top human players who had reached 10 dan.
- **Suphx oracle guiding** [verified, same source]:
  - First train an oracle with perfect information (opponents' tiles and the wall) by RL.
  - Then drop the perfect features out with probability decaying γ_t: 1→0.
  - Continue training with the learning rate cut to 1/10 and rejection of samples with large importance weights. Without these two tricks, continued training was "not stable".
  - RL-2 (with oracle guiding) beat RL-1 in stable rank over 1M evaluation games (shown only as box plots).
- [not re-verified] **Poker.**
  - DeepStack used continual re-solving with depth-limited search and learned counterfactual-value networks — [Moravčík et al. 2017, Science](https://www.science.org/doi/10.1126/science.aam6960).
  - Pluribus computed an MCCFR blueprint offline and used real-time depth-limited search, letting players choose among several continuation strategies at the leaves. It beat elite professionals in 6-player no-limit hold'em — [Brown & Sandholm 2019, Science](https://www.science.org/doi/10.1126/science.aay2400); method in [Brown, Sandholm & Amos 2018, "Depth-Limited Solving", NeurIPS](https://arxiv.org/abs/1805.08195).
  - ReBeL "provably converges to a Nash equilibrium in any two-player zero-sum game" and reduces to something like AlphaZero in perfect-information games. It reached superhuman heads-up no-limit hold'em with less domain knowledge [verified abstract] — [Brown et al. 2020](https://arxiv.org/abs/2007.13544).
  - Student of Games unifies guided search, self-play learning and game-theoretic reasoning (growing-tree CFR) across chess, Go, poker and Scotland Yard — [Schmid et al. 2023, Science Advances](https://www.science.org/doi/10.1126/sciadv.adg3256).
- [not re-verified] **DeepNash (Stratego)** uses model-free R-NaD without any search, because the hidden information is huge and search is intractable. It ranked in the top 3 on the Gravon platform with about an 84% win rate against humans — [Perolat et al. 2022, Science](https://www.science.org/doi/10.1126/science.add4679)
- **Scrabble precedent.**
  - Maven combined a selective move generator, simulation of likely game continuations, and B* endgame search, and was the first program shown to be world-championship caliber in Scrabble — [Sheppard 2002, AIJ 134:241–275](https://web.cecs.pdx.edu/~bart/cs510games-summer2002/papers/maven.pdf) (search summary, not full-text verified).
  - Quackle followed the same simulation principles — [Medium: "Scrabble is nowhere close to a solved game"](https://medium.com/@14domino/scrabble-is-nowhere-close-to-a-solved-game-6628ec9f5ab0).
  - [not re-verified] Inferring the opponent's rack from their last play gave measurable gains — [Richards & Amir 2007, "Opponent Modeling in Scrabble", IJCAI](https://www.ijcai.org/Proceedings/07/Papers/235.pdf).

### Inferences
- Scrabble has high leaf correlation, because most of the opponent's possible racks lead to similar outcomes for a given move. It also has fast disambiguation: the opponent's rack is largely redrawn every turn, and the bag empties toward the end. By Long et al.'s analysis, PIMC/determinized simulation should be near-optimal, which matches the success of Maven, Quackle, Macondo and MAGPIE.
- Strategy fusion and non-locality matter mainly in the endgame and pre-endgame, where the unseen tiles are exactly known (the endgame is perfect-information), or nearly so. In the endgame Corvid already searches. The pre-endgame (1–6 tiles in the bag) is where a proper belief and search treatment pays most.
- The poker-style methods (ReBeL, Student of Games, DeepStack, Pluribus) are overkill for Scrabble's hidden information, since there is no meaningful bluffing equilibrium. Their *search architecture* still transfers: a blueprint plus real-time depth-limited search, with a learned value at the leaves.
- **Suphx gives two directly transferable ideas.**
  - (a) pMCPA is a parametric version of simulation, so it could be distilled into a fast "sim-like" adaptation, though in Suphx it was too slow to deploy.
  - (b) Oracle guiding: train a Corvid value/policy head that sees the opponent's rack and the bag order, then anneal those features away. This could speed up learning of leave and defensive concepts. The particle-filter belief is the natural non-oracle input once the oracle features are dropped.
- DeepNash's no-search result applies where search is intractable. Scrabble search is cheap per sample (an exact simulator) and engines exploit it heavily, so a no-search learned agent is structurally disadvantaged against simmers. That matches the −25 points/game gap.

### Gaps
- I could not open the full Pluribus, DeepStack, Student of Games or DeepNash papers this session, so the specific numbers above are from memory of the primary papers and should be checked.
- I found no source for NooK or Alpha-mu Bridge numbers, or for Hearthstone determinized MCTS results, within the call budget.
- I found no published quantitative test of Long et al.'s leaf-correlation and disambiguation metrics on Scrabble.

## 4. "Search on top of a learned blueprint": general finding and reported magnitudes

### Takeaway
Across Hanabi, backgammon, Mahjong and Go, adding test-time search or rollouts on top of a strong learned policy reliably gives large gains. Simple Monte Carlo rollout policy improvement, which plays out each candidate under the blueprint and picks the best mean, is provably at least as good as the blueprint and captured most of the available gain in the stochastic games. Corvid is the TD-Gammon-1-ply equivalent playing against opponents who already have rollouts.

### Cited Findings
- **SPARTA (Lerer, Hu, Foerster, Brown, AAAI 2020)**, 2-player Hanabi, mean score out of 25 (perfect-game rate in parentheses) [verified] — [arXiv 1912.02318](https://arxiv.org/abs/1912.02318):

  | Blueprint | No search | Single-agent search | Multi-agent search |
  |---|---|---|---|
  | SmartBot | 22.99 (29.6%) | 24.21 (59.1%) | 24.46 (64.8%) |
  | DQN | 23.45 (46.8%) | 24.30 (63.5%) | 24.49 (67.7%) |
  | SAD | 24.08 (56.1%) | 24.53 (71.1%) | 24.61 (75.5%) |

  - Search "monotonically" improves every blueprint and roughly halves the gap to a perfect score.
  - Method:
    - Maintain an exact Bayesian belief over the partner's hand.
    - Sample hands from it and run Monte Carlo rollouts of each legal action under the blueprint.
    - Use a UCB-style prune: after at least 100 rollouts per action, drop actions more than 2 standard deviations below the best.
    - Deviate from the blueprint only if search's expected value beats the blueprint action by more than 0.05.
  - UCB pruning plus the deviation threshold cut rollouts per step by 10×.
  - Cost: about 2 core-hours per game for single-agent search with SmartBot. Multi-agent search needed about 1,000× more rollouts.
  - The authors prove that search cannot hurt expected reward, up to an error bound that shrinks with more Monte Carlo rollouts.
- **Search distilled back into a policy.** CloneBot, trained by imitation on single-agent-search play over SmartBot, scored 23.32, up from SmartBot's 22.99 but well below search's 24.21. With search on top it reached 24.37 [verified] — [arXiv 1912.02318](https://arxiv.org/abs/1912.02318)
- **Backgammon.** Monte Carlo rollouts with the net as policy removed 69–85% of per-move equity loss (3.2–6.6× reduction), turning a −0.5 ppg linear net into an even match against TD-Gammon 2.1 1-ply [verified] — [Tesauro & Galperin](https://arxiv.org/html/2501.05407v1)
- **Mahjong.** Run-time policy adaptation by rollouts gave a 66% win rate against the same policy without adaptation [verified] — [Suphx](https://arxiv.org/abs/2003.13590)
- [not re-verified] **Go.** MCTS adds about 2,100 Elo over the raw AlphaGo Zero network — [Silver et al. 2017](https://www.nature.com/articles/nature24270)
- [not re-verified, attribution only] Noam Brown has said in public talks that adding search to poker AIs was worth the equivalent of scaling the model by about 100,000×. I found no written primary source this session.

### Inferences
- SPARTA's design maps almost one-to-one onto a "Corvid-sim":
  - The exact belief becomes Corvid's particle filter over the opponent's rack.
  - The blueprint is Corvid's TD policy, used for both sides in rollouts.
  - Candidates are the top-k moves by the net.
  - Rollouts are 2–4 plies and truncated with the net's value, as in Tesauro–Galperin.
  - Use UCB / Sequential-Halving pruning, and deviate from the net's move only past a threshold.
  - Expected result: most of the −25 pts/game gap should close, because simmers are this same algorithm with a weaker static evaluator.
- **Distillation alone is insufficient.** CloneBot recovered only about 27% of SPARTA's gain. Training on sim-improved targets (expert iteration) helps but does not replace run-time search. Corvid needs both: search at test time, and search-improved targets to keep improving the blueprint.
- **Compute budget.** Macondo/MAGPIE typically sim tens to hundreds of candidates for a few seconds each. A 228k-parameter net costs about the same per evaluation as a leave-table lookup plus a move generator, once the GPU is batched. Movegen dominates the cost, not the network.

### Gaps
- I found no published head-to-head between a learned-evaluator simmer and a heuristic simmer in Scrabble.
- I have no exact figures on Macondo or MAGPIE sim budgets (iterations, plies) in their default bot settings. This should come from the engine-focused research notes.

## 5. Long-horizon credit assignment under luck: Suphx global reward prediction and similar ideas

### Takeaway
In high-luck games, raw outcomes are poor learning signals. Successful systems replace them with a learned predictor of the final outcome (Suphx), with bootstrapped TD targets (TD-Gammon), or with luck-corrected targets (backgammon variance reduction, already used by Corvid). Corvid's biggest remaining credit-assignment issue is probably the *objective* (spread vs. win probability), which Suphx's global-reward example addresses directly.

### Cited Findings
- **Suphx global reward predictor** [verified] — [Li et al. 2020](https://arxiv.org/abs/2003.13590):
  - A Mahjong game is 8–12 rounds, and the game reward depends on the final rank. Per-round scores mislead: a leader may deliberately let others win a late round to keep rank 1.
  - Suphx trains Φ, a 2-layer GRU plus 2 fully connected layers, on logs of top human players by MSE to predict the final game reward from the current and previous rounds. Per-round RL reward is the change in Φ.
  - RL-1 (with Φ) beat RL-basic (raw round score) in stable rank.
  - Qualitatively, the agent learned to play safe when far ahead in the last round instead of chasing a round win.
  - Each agent was trained on 1.5M games with 44 GPUs for 2 days and evaluated on 1M games.
- TD-Gammon learned from final outcome only, through TD(λ) bootstrapping, which worked because of dice-driven exploration, guaranteed termination and a smooth value [verified] — [Tesauro 1995](https://bkgm.com/articles/tesauro/tdl.html)
- Truncated rollouts that end with the net's value estimate have less variance than full rollouts, because there are fewer random steps and the final value is real-valued instead of win/loss [verified] — [Tesauro & Galperin](https://arxiv.org/html/2501.05407v1)
- A Scrabble-specific study decomposes game-outcome variance into skill and tile luck — [arXiv 1107.2456, "Variance Decomposition and Replication in Scrabble"](https://arxiv.org/pdf/1107.2456) (found, not read; relevant to calibrating luck adjustment and evaluation sample sizes).

### Inferences
- Corvid's luck-adjusted TD(λ) targets already implement the backgammon idea: subtract each draw's luck, measured as value after the draw minus the expectation over draws. The particle filter could extend this to the opponent's draws.
- **Suphx-style lesson for Scrabble.** Train the value head on *win probability*, conditioned on spread and tiles remaining, rather than on spread alone. Choosing moves to maximize spread loses games when ahead or behind late. Engines simulate win% with spread as a tiebreaker. A two-headed target (win prob plus spread) mirrors Φ's role.
- **Oracle-style value training.** A value net that sees the true bag order and opponent rack has much lower target variance. It can be used as a teacher, or as an "oracle critic" for luck adjustment, while the deployed net sees only the belief. This combines Suphx oracle guiding with variance reduction.
- **Evaluation.** Large luck variance means engine head-to-heads need thousands of games, or duplicate/mirrored tile sequences, to resolve differences of about 5 points/game. Suphx used 1M fixed deals, and Corvid's luck-adjusted outcomes can serve as a variance-reduced estimator.

### Gaps
- Suphx reports only box plots, with no numeric stable-rank deltas for global reward prediction or oracle guiding in isolation.
- I found no paper applying a learned global-reward predictor to Scrabble, and no comparison of spread vs. win% value targets for learned Scrabble agents.

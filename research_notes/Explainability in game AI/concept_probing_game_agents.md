# Concept probing and knowledge-acquisition analysis of self-play game agents

Scope: methods, findings, requirements and pitfalls of concept-probing work on game agents, for planning an explainability paper on "Corvid" (228k-param, 32-ch x 4-block ResNet Scrabble agent, TD(lambda) self-play, checkpoints every 5 iterations from 5 to 100; Q/value/margin/win heads).

Verification legend: items marked **[verified]** were read in the primary source during this research (full text for McGrath 2022 and Schut 2023; abstract pages for others). Items marked **[unverified: prior knowledge]** come from background knowledge and were not re-checked against the source in this session. Treat them as leads to confirm before citing.

---

## Q1. McGrath et al. 2022 (PNAS), "Acquisition of chess knowledge in AlphaZero": method, findings, limitations

### Takeaway
McGrath et al. trained L1-regularised (sparse) linear or logistic probes from every ResNet block's activations, at many training checkpoints, onto Stockfish 8 evaluation sub-terms plus 116 hand-coded concepts. They plotted the test r^2 in "what-when-where" grids (layer x training step). They then paired this with an analysis of how opening play evolved, compared with human history, and with NMF on activations. Their headline finding is a "critical period" around 25k-64k training steps (out of 1M). In that window, many concepts become linearly decodable and opening play changes rapidly. The authors say plainly that probe accuracy shows correlation, not use.

### Cited Findings
**Bibliographic**
- Authors: Thomas McGrath, Andrei Kapishnikov, Nenad Tomašev, Adam Pearce, Demis Hassabis, Been Kim, Ulrich Paquet, Vladimir Kramnik. arXiv:2111.09259, v1 17 Nov 2021, v3 18 Aug 2022; PNAS DOI 10.1073/pnas.2206625119 (PNAS 2022). 69 pages, 44 figures [verified] — [arXiv abs](https://arxiv.org/abs/2111.09259)
- Three strands: probing for human concepts ("when and where"), behavioural analysis of openings with qualitative commentary from GM Vladimir Kramnik, and a preliminary look at low-level representations [verified] — [arXiv abs](https://arxiv.org/abs/2111.09259)

**Model and training setup that was probed**
- 20 layers: a first convolution to 256 channels, then 19 ResNet blocks. Activations are taken where the skip connections meet, so z_l ∈ R^{8x8x256} = 16,384 activations per layer. Only the "torso" is probed, not the heads [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)
- 1,000,000 training steps, batch 4096. Self-play networks are refreshed every 1000 steps. The buffer holds the last 1M positions, with about 30 positions sampled per game. Input is 8x8x119 (8-ply history) [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)

**Probe method**
- Concepts: the public sub-functions of Stockfish 8's evaluation function (material, imbalance, king safety, mobility, space, threats, total score, etc.), computed for both the player and the opponent. Stockfish 8 was chosen deliberately because it is a hand-crafted evaluation that predates NNUE. They also used **116 custom concepts** (forks, pins, contested open files, pawn-structure features, in_check, can_capture_queen, ...) [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)
- Data: about 10^5 games sampled at random from the ChessBase archive of *human* games, then deduplicated by FEN. Continuous concepts used 10^5 training positions plus 3x10^4 validation and 3x10^4 test positions. Binary concepts were class-balanced, with training sets between 50,363 and 10^5 positions. The same human positions are used for every checkpoint, which avoids distribution shift from the policy changing over training [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)
- Probe: g(z) = w^T z + b, fitted by minimising MSE + λ||w||_1 + λ|b| for continuous concepts, or a logistic version for binary ones. λ was chosen on validation data from {0.003, 0.006, 0.01} (continuous) or {0.01, 0.1} (binary). The paper frames this as related to concept activation vectors (CAV/TCAV) [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)
- Score: test r^2 for continuous concepts. For balanced binary concepts, the gain in accuracy over random guessing, normalised. One probe is trained for each (concept, layer, checkpoint) [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)
- **"What-when-where" plot**: a grid of probe score with network depth on one axis and training step on the other, one grid per concept [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)
- **Controls**: (i) regression from the raw input z_0, which shows what network computation adds; the paper notes that "even an untrained network substantially increases the dimensionality" compared with the input; (ii) a random-concept control, with target ~ N(0,1), to rule out mere separability of arbitrary points. They also discuss the data-processing inequality: layers cannot *create* information, they only make it linearly available to a bounded probe [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)
- Concept-to-value regression (Sec. 4.6): a generalised linear model predicts the value head v_θt(z_0) from six standardised high-level Stockfish concepts (imbalance, king safety, material, mobility, space, threats), and the weights are tracked over training. A related regression recovers piece values [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)

**Key quantitative findings**
- "Many concepts begin to increase in accuracy around 32,000 steps," described as "a period of rapid development in both AlphaZero's representations and opening play" [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)
- Stockfish 8 total score: r^2 > 0.75 after 10 layers from 64,000 steps onwards. It rises substantially only after 16k steps and plateaus at about 128k steps. The authors say this pattern "occurs repeatedly across a wide range of concepts" [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)
- Threat, check and queen-capture concepts become more decodable progressively over the early layers. The authors attribute this to 3x3 convolutions needing several layers to propagate long-range piece moves, and the NMF factors corroborate it [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)
- Material and imbalance: after about 10^5 steps, imbalance becomes *less* decodable in later layers. Even simple piece-count material difference is predictable only after training (despite being in the input planes), which reflects the sparsity constraint [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)
- Value regression: material is the first concept to be used, from 16k steps. King safety, threats and mobility are used from 32k steps onward. Space gets a low weight and emerges late. Imbalance gets a small negative weight. Piece values converge towards conventional values after about 128k steps [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)
- Openings: AlphaZero starts with a near-uniform prior and *narrows* its options. Human history went the other way: early dominance of 1.e4, later *broadening*. 1.d4 and 1.e4 are "discovered" after about 25k steps and adopted within about 30k steps. Basic openings are adopted rapidly in the 25k-60k window. They used three seeds for first-move preferences. In the Ruy Lopez, different seeds converge to the Berlin (3...Nf6) or another main reply. Suggested sequence: piece value → explosion of basic opening knowledge → slower refinement [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)
- The timing of the critical period depends on the training configuration, for example the refresh rate of the self-play networks. They checked that it is not an artefact of draining the random initial buffer, which empties before 250 steps [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)

**NMF (unsupervised)**
- Each layer's non-negative activations are reshaped into a square x channel matrix (64 x 256) and factorised into K = 36 factors per block, giving 720 block/factor pairs, which were released online. Factors are visualised by overlaying them on the board [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)
- Interpretable factors include partial diagonal-move computation in layer 1 (only ≤3 squares), a count of opponent pieces that can reach a square (layer 3), and "good moves for the current player" squares. "Most factors in later layers remain unexplained" [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)
- They also compute input-activation covariance to find feature detectors (Sec. 7.2) [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)

**Stated limitations (Sec. 4.5 and elsewhere)**
- Probe architecture: sparsity is needed at 16k dimensions, but it hurts *spatially* represented concepts. Information can be fully present and still give r^2 < 1. They suggest gated linear networks, information-bottleneck, MDL or Bayesian probes [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)
- Subjective or composite concepts (e.g., "threats"): when r^2 is low, it is unclear whether the components are missing or AlphaZero simply values them differently. The Stockfish 8 ground truth is itself an arbitrary choice [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)
- There is no threshold r^2 at which a concept counts as "present". The comparison across layers and time, and sharp jumps, are taken as stronger evidence [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)
- "High regression score is only a proxy of concept encoding." The probe may pick up a confounder. Intervention is the standard fix, but concepts are entangled (e.g., one cannot set can_capture_queen = 0 without changing in_check under a pin). Intervening on activations may push the network off-distribution. The work claims "proximate correlation... not causation" [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)
- NMF interpretations are qualitative and need quantitative validation, "ideally by intervening on the input" [verified] — [arXiv PDF v3](https://arxiv.org/pdf/2111.09259v3)

### Inferences
- Requirements: white-box access to every checkpoint (Corvid already has 20), a fixed probe dataset of positions labelled with concept values by an external oracle, and modest compute. Each probe is a lasso or logistic regression, so concepts x layers x checkpoints is a few thousand convex fits, which is trivial at Corvid's scale.
- Analogue for Corvid: Quackle- or "superleave"-style leave values stand in for Stockfish 8's eval terms. Hand-coded features stand in for the custom concepts: V/C balance, S/blank held, duplicate tiles, bingo lanes open, TWS exposure, tiles remaining, turnover. Human-game positions (e.g., annotated tournament GCG files) stand in for ChessBase. Using a fixed *external* position set, as McGrath did, avoids confounding with Corvid's own changing self-play distribution.
- McGrath's input-regression control matters more for Scrabble. Many concepts (leave value, V/C balance, S/blank retention) are close to linear functions of the rack *input planes*, so "decodable" means little unless it beats z_0. The sparse-probe caveat about spatial concepts also carries over: bingo lanes and TWS exposure are spatial on a 15x15 board.
- Corvid's 4 blocks give only about 5 "where" points. The "when" axis (20 checkpoints) and concept-to-head regressions (Sec. 4.6 style, onto the Q/value/margin/win heads) are likely to carry more of the paper.
- Opening-evolution analogue: compare how Corvid's preferences develop over checkpoints with the history of human Scrabble strategy, for example exchange rates, leave-keeping and opening-move placement. These are rough analogues of McGrath's narrowing-vs-broadening comparison.

### Gaps
- PNAS volume and issue numbers for McGrath 2022 were not confirmed (pnas.org returned 403). [unverified: prior knowledge] PNAS 119(47), e2206625119, Nov 2022.
- I did not read the Kramnik qualitative commentary section or Appendix C (multi-seed openings) in detail.

---

## Q2. Schut et al. 2023/2025, "Bridging the Human-AI Knowledge Gap: Concept Discovery and Transfer in AlphaZero"

### Takeaway
Schut et al. move from probing for *known* concepts to *discovering* new ones. Each concept is a sparse vector in layer-19 activation space, found by a convex L1-minimisation that separates contrasting positions. For "dynamic" concepts, these are the optimal vs sub-optimal MCTS rollouts. Concepts are then filtered for teachability (can a weaker AlphaZero student learn them from prototypes?) and novelty (better explained by AlphaZero's own latent basis than by a basis from human games). Four elite grandmasters improved on held-out puzzles after studying prototypes, with gains of +6 to +42 percentage points.

### Cited Findings
- Authors: Lisa Schut, Nenad Tomašev, Tom McGrath, Demis Hassabis, Ulrich Paquet, Been Kim. arXiv:2310.16410 v1, 25 Oct 2023 (61 pp.) [verified] — [arXiv abs](https://arxiv.org/abs/2310.16410)
- Published version: "Bridging the human–AI knowledge gap through concept discovery and transfer in AlphaZero," PNAS 122(13): e2406675122, 26 Mar 2025, DOI 10.1073/pnas.2406675122 [verified via PMC/search listing] — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12002201); [OATML page](https://oatml.cs.ox.ac.uk/publications/202504_Schut_AZConcepts.html)
- Concept discovery: each concept gets a separate convex program that minimises the L1 norm of the concept vector v_{c,l} (for sparsity), subject to constraints requiring a larger inner product with activations where the concept is "present" than where it is not. Most experiments use layer 19 [verified] — [arXiv HTML v1](https://arxiv.org/html/2310.16410v1)
- Static concepts use labelled positions. **Dynamic concepts**, the focus, use MCTS: the optimal rollout is contrasted with sub-optimal rollouts at several depths, which uses "the full AZ machinery, both the policy value network and MCTS tree" [verified] — [arXiv HTML v1](https://arxiv.org/html/2310.16410v1)
- Teachability filter: (1) measure a student network's baseline on concept positions; (2) train the student with AlphaZero as teacher, minimising KL to AZ's policy on training prototypes; (3) measure top-1 move agreement with AZ on held-out prototypes, compared with random AZ positions. Prototypes are the top 2.5% of positions by concept score (static) or the MCTS-derived positions (dynamic). The student is the latest AZ checkpoint whose top-1 policy overlap with the teacher is < 0.2. This filter removes **97.6%** of candidate concepts [verified] — [arXiv HTML v1](https://arxiv.org/html/2310.16410v1)
- Novelty filter: candidate positions are those where two AZ versions about 75 Elo apart disagree on the best move. They compare latent matrices from 17,184 AZ self-play positions and 17,184 human-game positions using rank and SVD. Novelty score is the difference in a concept's reconstruction error using the human basis vs the AZ basis. A concept is kept if the AZ basis reconstructs it better for every k. This removes a further **27.1%** [verified] — [arXiv HTML v1](https://arxiv.org/html/2310.16410v1)
- Grandmaster study: four GMs, anonymised, one rated 2600-2700 and three 2700-2800. Phase 1 is a baseline attempt at puzzles. Phase 2 is studying AZ's lines on those puzzles. Phase 3 is a test on unseen puzzles from the same concepts. Each GM saw 36-48 puzzles. Phase 1 → Phase 3 scores: GM1 0% → 42%, GM2 33% → 58%, GM3 25% → 42%, GM4 38% → 44%. Improvement did not correlate with Elo [verified] — [arXiv HTML v1](https://arxiv.org/html/2310.16410v1)
- The published version describes the GMs as former or current world champions [secondary summary; not checked in the PNAS text] — [PMC listing via search](https://pmc.ncbi.nlm.nih.gov/articles/PMC12002201)
- Stated caveats: variable puzzle difficulty and quality, teachability measured on an AI student may not transfer to humans, "overthinking" (GMs mentioned AZ's move but did not choose it), and a very small n, making this a proof of concept [verified for the first three in arXiv; small-n framing from secondary summary] — [arXiv HTML v1](https://arxiv.org/html/2310.16410v1); [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12002201)

### Inferences
- Requirements: white-box access to activations, the search tree (for dynamic concepts), a weaker checkpoint to act as student (Corvid's early checkpoints work for this), a corpus of human games for the novelty basis, and a human study for validation.
- The dynamic-concept recipe maps well onto Corvid's Q head. "Chosen move vs runner-up moves" in Corvid's candidate list, or in a simulation-based search if one is used, can supply the contrastive pairs without MCTS. Corvid's own checkpoint ladder (5...100) gives the student/teacher pairs for teachability. Human tournament games provide the novelty basis.
- Stochasticity matters here. In Scrabble the "optimal rollout" depends on tile draws, so contrasting sets would need to average over sampled bags or racks. This is an open design question, since no source covers it.
- A Scrabble-expert validation study, a small Phase 1/2/3 design like Schut's with a few expert players, is feasible and would echo the GM study.

### Gaps
- I did not read the second half of the arXiv HTML (from the conclusion onward), so the full stated limitations section was not read.
- I did not confirm whether the PNAS version changes the method or the numbers from arXiv v1.

---

## Q3. Other game-agent interpretability work

### Takeaway
After AlphaZero, the literature splits into (a) probing and behavioural tests on small or open AlphaZero-style agents (Hex, reduced chess boards, Go-with-language), (b) mechanistic and causal work on Leela Chess Zero and Leela Zero (lookahead, ladders), and (c) world-model probing and SAEs on sequence models of board games (Othello-GPT, chess-GPT). I found no SAE or probing work on KataGo itself.

### Cited Findings
**Hex (Lovering et al., NeurIPS 2022)**
- Charles Lovering, Jessica Zosa Forde, George Konidaris, Ellie Pavlick, Michael L. Littman. arXiv:2211.14673 (Nov 2022), NeurIPS 2022. They apply two NLP evaluation methods to AlphaZero in Hex: model probing and behavioural tests. Concepts are board templates such as the "bridge", divided into short-term concepts (sufficient for an immediate win) and long-term ones [verified, abstract-level] — [arXiv](https://arxiv.org/abs/2211.14673v1); [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/a705747417d32ebf1916169e1a442274-Abstract.html); [project page](https://cjlovering.github.io/pages/alphatology)
- Findings: short-term end-game concepts are best encoded in the *final* layers and long-term planning concepts in the *middle* layers. **MCTS finds concepts before the network learns to encode them.** Probing alone is insufficient, because information may be encoded but not used, which motivates their behavioural tests of concept use [verified, abstract-level] — [arXiv](https://arxiv.org/abs/2211.14673v1)

**Reduced-board chess (Hammersborg & Strümke)**
- "Reinforcement Learning in an Adaptable Chess Environment for Detecting Human-understandable Concepts," arXiv:2211.05500 (2022). An adaptable small-board chess environment with self-play agents (e.g., 4x5 board, 100 iterations x 250 games) and open code for McGrath-style concept detection. The motivation is that the AlphaZero method needs huge resources (about 44M self-play games) [verified via search summary] — [arXiv](https://arxiv.org/abs/2211.05500v1)
- Follow-ups: "Information based explanation methods for deep learning agents" (Scientific Reports, Aug 2024), which re-implements the concept detection on large open-source chess models at 8x8 [search summary only] — [DOAJ](https://doaj.org/article/865abf248957414f875a22616317b542). Also "Concept backpropagation" (2023 preprint), which perturbs the input guided by a probe to maximise a concept [search summary only; arXiv id not confirmed, possibly 2307.12601 or 2309.09702] — [arXiv candidate](https://arxiv.org/pdf/2307.12601v1.pdf)
- This line is the most direct precedent for a *small, cheap* self-play agent like Corvid.

**Stockfish NNUE probing (IJCAI 2023)**
- "Unveiling Concepts Learned by a World-Class Chess-Playing Agent," IJCAI 2023. Uses ridge-regression probes on Stockfish's NNUE. It reports that the small network's information is so compressed that concepts are hard to separate linearly from random samples [search summary; authors not confirmed, [unverified: prior knowledge] Pálsson & Björnsson] — [IJCAI](https://ijcai.org/proceedings/2023/541)
- Relevance: Corvid is also tiny (228k parameters), so expect the same compression problem for linear probes.

**Leela Chess Zero lookahead (Jenner et al., NeurIPS 2024)**
- Erik Jenner, Shreyas Kapur, Vasil Georgiev, Cameron Allen, Scott Emmons, Stuart Russell. arXiv:2406.00877 (June 2024), NeurIPS 2024 poster. Uses only Leela's policy network, with no search [search summary of arXiv/NeurIPS] — [arXiv](https://arxiv.org/abs/2406.00877v1); [NeurIPS](https://neurips.cc/virtual/2024/poster/96336)
- Three lines of evidence: (1) activation patching on the squares of future moves has outsized causal effects; (2) attention heads move information "forward and backward in time"; (3) a simple probe predicts the optimal move 2 turns ahead with **92%** accuracy (in their puzzle set). Stated limits: no full mechanism, a single line of play, a focus on complex puzzle positions [search summary] — [arXiv](https://arxiv.org/abs/2406.00877v1)
- Follow-up: Diogo Cruz (2025), "Understanding the learned look-ahead behavior of chess neural networks," arXiv:2505.21552. Reports context-dependent lookahead up to about 7 plies [search summary] — [arXiv](https://arxiv.org/pdf/2505.21552)
- Methodological model for Corvid: patch residual activations at board squares involved in a future play (e.g., a hook or lane), then measure the change in the Q head. This is a causal test that probing cannot give.

**Sparse autoencoders / dictionary learning on chess and board-game models**
- Contrastive SAEs for interpreting *planning* in Leela Chess Zero: arXiv:2406.04028 (June 2024, cited as Poupart 2024). Contrasts states along chosen plans and gives a taxonomy of strategic features [search summary] — [arXiv](https://arxiv.org/abs/2406.04028v1)
- Karvonen et al., "Measuring Progress in Dictionary Learning for Language Model Interpretability with Board Game Models," arXiv:2408.00113 (2024). Over 500 SAEs on chess- and Othello-transcript transformers, scored with board-state metrics (coverage, reconstruction) based on known concepts [search summary] — [arXiv](https://arxiv.org/html/2408.00113v2); [LessWrong post](https://www.lesswrong.com/posts/EWhA4pyfrbdSkCd4G/evaluating-sparse-autoencoders-with-board-game-models). [unverified: prior knowledge] Published at NeurIPS 2024; Karvonen also showed linear board-state and Elo probes in chess-GPT (arXiv:2403.15498).
- "Tracing the Thought of a Grandmaster-level Chess-Playing Transformer," arXiv:2604.10158 (2026). Sparse replacement layers for the MLP and attention of Leela's BT4 transformer, with features checked against rule-based chess concepts. Code: GitHub JacklE0niden/Leela-SAEs [search summary; not read] — [arXiv](https://arxiv.org/html/2604.10158)
- I found no dedicated 2025 SAE paper on Leela or AlphaZero ResNets. SAE work on chess is mostly on transformers, not convolutional ResNets like Corvid.

**Go: Leela Zero and KataGo**
- "Inside the mind of a superhuman Go model: How does Leela Zero read ladders?" (Haoxing Du et al., Alignment Forum/LessWrong, 2023). The residual stream has a privileged basis with persistent interpretable channels. A small set of components is causally responsible for ladder-breaker detection. The work is explicitly mechanistic, not concept-based [search summary] — [Alignment Forum](https://www.alignmentforum.org/posts/FF8i6SLfKb4g7C4EL/inside-the-mind-of-a-superhuman-go-model-how-does-leela-zero)
- Tomlin, He & Klein, "Understanding Game-Playing Agents with Natural Language Annotations," arXiv:2204.07531 (15 Apr 2022). Releases 10,000 human-annotated Go games and linearly probes intermediate layers of imitation-learned and RL policy networks for mentions of terms such as "ko" and "atari". Terms are "nontrivially encoded" and best predicted from *later* layers [verified, abstract] — [arXiv](https://arxiv.org/abs/2204.07531). [unverified: prior knowledge] ACL 2022 short paper.
- I found no concept-probing or SAE paper on KataGo. The KataGo adversarial-policy work (Wang et al. 2023, cyclic-group attacks) is about robustness, not probing [unverified: prior knowledge].

**Othello-GPT world models** [all unverified: prior knowledge; not fetched this session]
- Li et al., "Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task," ICLR 2023, arXiv:2210.13382. Linear probes for the board state (black/white/empty) did poorly, while non-linear MLP probes reached high accuracy. Probe-guided interventions changed the model's legal-move predictions, which is causal evidence.
- Nanda, Lee & Wattenberg, "Emergent Linear Representations in World Models of Self-Supervised Sequence Models," BlackboxNLP 2023, arXiv:2309.00941. Re-encoding the board as "mine/theirs" relative to the player to move made it *linearly* decodable, and linear vector-arithmetic interventions worked.
- Lesson: a probe's failure can come from the human choice of concept basis (absolute vs player-relative), not from the network lacking the information. Corvid has an analogous symmetry: "my leave" vs "opponent's unseen tiles", and the spread from the player-to-move perspective.

**TCAV** [unverified: prior knowledge]
- Kim et al., "Interpretability Beyond Feature Attribution: Quantitative Testing with Concept Activation Vectors (TCAV)," ICML 2018, arXiv:1711.11279. A CAV is the normal of a linear classifier separating concept examples from random ones in a layer. TCAV score is the fraction of inputs whose output gradient has a positive directional derivative along the CAV. It includes statistical testing against CAVs trained on random splits. McGrath 2022 explicitly builds on CAVs, and Been Kim is a coauthor of both McGrath and Schut [CAV link verified in McGrath text] — [McGrath arXiv PDF](https://arxiv.org/pdf/2111.09259v3)
- Applied to Corvid, TCAV would ask whether moving along the "S-retention" CAV raises the Q-value of plays that keep an S. This is a gradient-based sensitivity test, a step towards causal relevance.

**Recent general concept-probing methodology**
- "Concept Probing: Where to Find Human-Defined Concepts," arXiv:2507.18681 (2025). On choosing layers for concept probes [search hit only; content not read] — [arXiv](https://arxiv.org/pdf/2507.18681)

**Atari/RL**
- I found nothing directly relevant in this pass. See Gaps.

### Inferences
- The closest methodological templates for Corvid are McGrath (what-when-where, input and random controls), Lovering/Hex (probing plus behavioural tests of *use*, and timing of MCTS vs network), Hammersborg & Strümke (cheap small-agent replication), and Jenner (activation patching on board locations tied to future plays).
- Because Corvid is a small ResNet, NMF on spatial activations (McGrath Sec. 7.1) and channel-level analysis (the Leela Zero "privileged basis" result) are probably more tractable than SAEs. With 32 channels, each channel can be inspected directly.

### Gaps
- I did not fetch the full Jenner, Lovering, Hammersborg, SAE or Othello papers. Numbers other than Jenner's 92% and the Hex layer findings come from abstract or search summaries.
- I found no KataGo probing paper and no 2025 SAE-on-AlphaZero-ResNet paper. They may exist but did not appear in two searches.
- I did not survey Atari/RL concept work, e.g., concept bottleneck agents or saliency critiques.

---

## Q4. Methodological pitfalls and controls

### Takeaway
High probe accuracy shows that information is present and *linearly accessible*, not that the agent *uses* it. The minimum control set is: (1) baselines from the input and from a randomly initialised or earliest checkpoint, (2) control tasks or random targets to measure probe selectivity, (3) causal tests (amnesic removal, activation patching, input interventions, TCAV sensitivity), and (4) explicit handling of correlated concepts. McGrath, Lovering and Jenner each show one or more of these.

### Cited Findings
- McGrath's controls: input-regression (z_0) and random Gaussian targets. They note that even an untrained network increases dimensionality relative to the input, so decodability from an untrained network is a meaningful baseline [verified] — [McGrath arXiv PDF](https://arxiv.org/pdf/2111.09259v3)
- McGrath on confounds: a probe "cannot tell if we are getting a confounder or the concept itself". Held-out test sets only show that the confounder generalises. Concepts are entangled (pin example), and activation interventions risk going off-distribution [verified] — [McGrath arXiv PDF](https://arxiv.org/pdf/2111.09259v3)
- Lovering (Hex): "information may be encoded but not used", so probing is paired with behavioural tests [verified, abstract] — [arXiv](https://arxiv.org/abs/2211.14673v1)
- Jenner (Leela): causal evidence comes from activation patching, beyond probe accuracy [search summary] — [arXiv](https://arxiv.org/abs/2406.00877v1)
- Leela Zero ladders: components identified as *causally* responsible by ablation and patching [search summary] — [Alignment Forum](https://www.alignmentforum.org/posts/FF8i6SLfKb4g7C4EL/inside-the-mind-of-a-superhuman-go-model-how-does-leela-zero)
- Hewitt & Liang 2019, "Designing and Interpreting Probes with Control Tasks," EMNLP 2019, arXiv:1909.03368. Control tasks assign random but consistent labels per input type. **Selectivity** = probe accuracy on the real task minus accuracy on the control task. Expressive probes can memorise control tasks, so low-capacity or regularised probes and reported selectivity are recommended [unverified: prior knowledge]
- Elazar et al. 2021, "Amnesic Probing: Behavioral Explanation with Amnesic Counterfactuals," TACL, arXiv:2006.00995. Remove the concept's linearly decodable information (iterative nullspace projection, INLP; Ravfogel et al. 2020) and measure the change in the model's *behaviour*. Includes a control that removes the same number of random directions [unverified: prior knowledge]
- Belinkov 2022, "Probing Classifiers: Promises, Shortcomings, and Advances," Computational Linguistics 48(1). A survey of probe pitfalls: baselines, probe capacity, correlation vs causation [unverified: prior knowledge]
- Random-network baselines: in NLP, probes on randomly initialised encoders can be surprisingly strong, so trained-minus-random is the quantity of interest. Zhang & Bowman 2018 is an example [unverified: prior knowledge]
- Othello-GPT: the choice of concept basis (absolute vs player-relative) changed linear decodability, so a failed probe does not prove absence [unverified: prior knowledge; see Q3]
- Stockfish NNUE (IJCAI 2023): in small, highly compressed networks, linear probes may fail to separate concepts from random samples [search summary] — [IJCAI](https://ijcai.org/proceedings/2023/541)

### Inferences
Concrete control package for Corvid:
1. **Input baseline**: probe from the raw input planes (rack, board). This is essential because leave value, V/C balance and S/blank retention are near-linear in the rack planes. Report the gain over input, not raw r^2.
2. **Random-init baseline**: same architecture, untrained weights, several seeds. Also the iteration-5 checkpoint as the earliest trained point.
3. **Selectivity**: Hewitt-Liang control tasks (random fixed labels per rack type or board pattern) and McGrath's random-target control. Report probe accuracy as a function of λ, since sparsity trades capacity against spatial concepts.
4. **Confound handling**: concepts are highly correlated in Scrabble. Leave value correlates with S/blank, V/C balance and bingo probability, and TWS exposure correlates with board openness and turnover. Use partial-r^2 or residualised targets (e.g., probe leave value after regressing out S/blank counts), matched or stratified datasets, and report a concept-correlation matrix.
5. **Causal**: (a) amnesic/INLP removal of a concept direction, measuring the change in Q rankings or value; (b) activation patching between paired positions that differ only in the concept (e.g., the same board with rack swapped AEINRST→AEINRSZ, or a TWS lane blocked vs open); (c) TCAV directional derivatives of the Q head along CAVs; (d) behavioural tests in the style of Lovering, e.g., does Corvid keep S/blank when that is objectively right?
6. **Distribution**: use a fixed external probe set (human tournament positions plus Corvid self-play from a fixed checkpoint) across all checkpoints, as McGrath did, so that the "when" curves are not distorted by policy drift.

### Gaps
- Hewitt & Liang, Elazar et al., Belinkov and the random-encoder baseline citations were not re-fetched. Confirm venue details and exact definitions before citing.
- I found no game-specific paper that formally applies Hewitt-Liang selectivity or amnesic probing to an AlphaZero-style agent. This may be a methodological gap Corvid can fill.

---

## Q5. Has concept probing been applied to games with chance or hidden information (backgammon, poker, Scrabble, Mahjong, Stratego)?

### Takeaway
I found no concept-probing or what-when-where-style study of a learned agent in backgammon, poker, Scrabble, Mahjong or Stratego. Interpretability work in these games is interpretable-by-design (e.g., decision-tree poker bots) or behavioural. This looks like a real gap, though my search was not exhaustive.

### Cited Findings
- An extended search for probing or interpretability in backgammon, poker, Stratego, Mahjong and Scrabble returned no concept-probing work. The results were general probing methods or chess work, plus a 2015 Stanford CNN-for-Stratego course report with no probing [search result] — [Stratego report](http://vision.stanford.edu/teaching/cs231n/reports/2015/pdfs/schuyler_final_report.pdf)
- Poker: a 2022 *Machine Learning* paper (vol. 111, pp. 3063-3083) addresses interpretability by training a poker bot with globally optimal decision trees inside CFR self-play. This is interpretable-by-design, not probing of a learned network [search summary] — [Springer PDF](https://link.springer.com/content/pdf/10.1007/s10994-022-06179-8.pdf)
- Hanabi (cooperative, hidden information): work on theory of mind and agent modelling exists, but none of it probes concepts in a network [search summary] — [Hanabi Challenge, arXiv:1902.00506](https://arxiv.org/abs/1902.00506); [ToM in Hanabi, arXiv:2101.09328](https://arxiv.org/pdf/2101.09328)
- [unverified: prior knowledge] Tesauro's TD-Gammon papers (1992, 1995 CACM "Temporal Difference Learning and TD-Gammon") qualitatively inspected hidden-unit weights and reported features resembling human backgammon concepts. They also described TD-Gammon changing human expert opening-play theory (e.g., the 2-1, 4-1 and 5-1 openings), a behavioural parallel to McGrath's opening analysis. This is the closest historical precedent for a stochastic game and is worth citing after confirmation.
- [unverified: prior knowledge] DeepNash for Stratego (Perolat et al., Science 2022) reports behavioural analyses (bluffing, deployment variety) but no representation probing.

### Inferences
- A Scrabble study would appear to be the first concept-probing / knowledge-acquisition study of a self-play agent in a game with both chance (tile draws) and hidden information (the opponent's rack). It would also have quantified human theory (superleaves) to serve as Stockfish-8-like ground truth. This is a strong novelty claim, but it should be worded as "to our knowledge" given the search limits.
- Chance and hidden information change the method. Concepts like the "unseen tile pool" or the "probability of drawing a bingo" are *beliefs*, so they can be probed as the network's implicit inference about the bag or opponent rack. That would be a new concept class with no analogue in perfect-information chess or Go. Targets are expectations over draws, so labels should be computed by enumeration or Monte Carlo, and probe scores interpreted against an irreducible-noise ceiling.
- With a TD(λ) learner instead of MCTS distillation, the Schut "dynamic concept" contrast and Lovering's "MCTS discovers before the network" comparison need a substitute, e.g., a simulation or rollout player vs the raw Q head.

### Gaps
- No exhaustive search was done on arXiv per game (e.g., "backgammon probe", "Mahjong Suphx interpretability", "Pluribus/ReBeL explanation"). The absence claim rests on two broad searches.
- TD-Gammon's hidden-unit inspection and opening-theory influence were not verified in primary sources this session.
- Prior Scrabble-AI interpretability (Maven, Quackle, Macondo) is likely hand-engineered evaluation, not learned-network probing. Not checked.

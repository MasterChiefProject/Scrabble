# Explainability/Interpretability of AI Agents in Games with Chance and Hidden Information (for "Corvid" Scrabble XAI paper)

Research date: 2026-12-01. Budget-limited pass (~15 tool calls). Items marked **[UNVERIFIED]** come from search-engine snippets I could not open, or from my prior knowledge without fetching the primary source. Several arXiv IDs of the form 26xx.xxxxx are 2026 preprints seen only through search snippets. They are new and not peer reviewed; check them before citing.

## Q1. Prior interpretability/explanation work on specific stochastic or imperfect-information game agents (backgammon, poker, Hanabi, Mahjong, Stratego, Bridge, StarCraft/Dota)

### Takeaway
Across these games, "explanation" is mostly qualitative behaviour description by the system's authors (DeepNash bluffing, Pluribus play style, TD-Gammon judged by experts) or a symbolic system that is interpretable by design (NooK). I found no mechanistic or probing study of the flagship superhuman agents (TD-Gammon, GNUbg/XG, Libratus/Pluribus/DeepStack, Suphx, DeepNash). The richest analytical line is in Hanabi, which looks at conventions at the behaviour level, not at internals.

### Cited Findings
**Backgammon**
- TD-Gammon learned from raw board encodings with no hand-designed features and reached roughly Neurogammon's level. Later versions added expert features: 198 inputs and 80 hidden units in later versions, 40 hidden units in v0.0. Sources disagree on the counts. — [Wikipedia: TD-Gammon](https://en.wikipedia.org/wiki/TD-Gammon); [TU Chemnitz lecture slides](https://tu-chemnitz.de/informatik/KI/scripts/ws0910/ml09_tdgammon.pdf)
- Kit Woolsey judged TD-Gammon's positional judgement superior to any human's, especially its weighing of risk against safety. This is an expert behavioural assessment, not an analysis of internals. — [Wikipedia: TD-Gammon](https://en.wikipedia.org/wiki/TD-Gammon)
- Pollack & Blair (1997/98) argued that TD-Gammon's success comes mainly from backgammon's stochastic dynamics, not from TD or backprop: dice smooth the value landscape and force exploration. This is relevant framing for why chance games are easy to learn but hard to explain. — [Pollack & Blair, Machine Learning 1998](https://cgi.cse.unsw.edu.au/~blair/pubs/1998PollackBlairML.pdf); [NIPS 1997 version](https://cgi.cse.unsw.edu.au/~blair/pubs/1997PollackBlairNIPS.pdf)
- A contemporaneous TD-style Othello study did analyse weights. It found the net learned weighted-squares and immediate-mobility patterns. This is a template for "what did the TD net learn" analyses. — [Leuski, "What a Neural Network Can Learn about Othello"](https://people.ict.usc.edu/~leuski/publications/papers/OPP/OPP.html)
- **[UNVERIFIED, from memory]** Tesauro's "Practical Issues in Temporal Difference Learning" (Machine Learning 8, 1992) shows Hinton-diagram plots of input-to-hidden weights for individual hidden units. He interprets some as spatially organized features such as blot-exposure / attack-related patterns. "Temporal Difference Learning and TD-Gammon" (CACM 38(3), 1995) discusses learned features qualitatively. I could not fetch either paper in this pass.
- GNU Backgammon has a built-in luck analysis: per-move luck, a luck-adjusted overall rating, and humorous luck-rate bands from "Cheater :-)" (>0.10) to "Go to bed". This is the most mature deployed "skill vs luck explanation" in any game engine. — [GNU Backgammon manual: Overall rating](https://www.gnu.org/software/gnubg/manual/html_node/Overall-rating.html); [GNUbg manual PDF](https://www.gnu.org/software/gnubg/manual/gnubg.pdf)
- I found no published interpretability study of the GNUbg or eXtreme Gammon networks' internals.

**Poker**
- DeepStack uses depth-limited re-solving with learned counterfactual value networks. Its explanations are in terms of exploitability, not human concepts. — [Moravčík et al., arXiv 1701.01724 / Science 2017](https://arxiv.org/pdf/1701.01724)
- A follow-up analysis of DeepStack's counterfactual value networks studies their errors and warns that value-net inaccuracies could make the strategy highly exploitable. It is the closest thing to a "network analysis" in neural poker. — [Analysis and Optimization of Deep Counterfactual Value Networks, arXiv 1807.00900](https://arxiv.org/pdf/1807.00900)
- Pluribus builds an offline "blueprint" strategy through self-play and refines it with real-time search. — [Brown & Sandholm, Science 2019](https://www.science.org/cms/asset/910714a7-ee2a-486e-9970-42fb893b08d9/pap.pdf)
- **[UNVERIFIED, from memory]** The Pluribus paper's commentary on behaviour notes that it uses "donk betting" and avoids limping, contrary to human convention. This kind of explanation is a behavioural summary by the authors. Libratus (Brown & Sandholm, Science 2018) likewise has no interpretability analysis beyond bet-sizing behaviour.
- Open-source work (robopoker) lists "mechanistic interpretability" as describing each abstraction bucket from sample hands. This is a third-party effort and not peer reviewed. — [krukah/robopoker on GitHub](https://github.com/krukah/robopoker)
- I found no dedicated study that explains DeepStack's, Libratus's, or Pluribus's decisions to humans.

**Hanabi (cooperative, hidden own hand)**
- The Hanabi Challenge frames theory of mind (reasoning about others' beliefs and intentions) as central to the game. — [Bard et al., arXiv 1902.00506](https://arxiv.org/pdf/1902.00506)
- Agents that use explicit beliefs: SPARTA search with exact belief tracking (AAAI-20), and Learned Belief Search with a supervised belief model over hidden hands. In both, the beliefs are explicit modules, not probed internals. — [Lerer et al., arXiv 1912.02318](https://arxiv.org/pdf/1912.02318); [Hu et al., Learned Belief Search, arXiv 2106.09086](https://arxiv.org/pdf/2106.09086)
- Other-Play (zero-shot coordination) and Off-Belief Learning study which conventions emerge. In OBL, higher levels build conventions from the order in which level-1 agents hint cards. — [Hu et al., Other-Play, arXiv 2003.02979](https://arxiv.org/pdf/2003.02979); [Hu et al., Off-Belief Learning, arXiv 2103.04000](https://arxiv.org/pdf/2103.04000)
- 2026 preprints quantify conventions in humans vs AI ("What and Where in Identifying and Quantifying Conventions"; "The Convention Gap"). The Convention Gap reports that humans exploit hints pointing to cards other than those touched, which no OBL level learns. **[snippet-only]** — [arXiv 2610.20205](https://arxiv.org/pdf/2610.20205); [arXiv 2609.11489](https://arxiv.org/pdf/2609.11489)
- Fuchs et al. build nested theory-of-mind beliefs into a deep RL Hanabi agent, as architecture rather than probing. — [arXiv 2101.09328](https://arxiv.org/pdf/2101.09328)
- A CHI'23 paper on "hidden rules" compares how humans and AI agents play Hanabi. — [ACM DL 10.1145/3544548.3581550](https://dl.acm.org/doi/10.1145/3544548.3581550)

**Stratego**
- In the DeepNash paper, the authors describe positive bluffing (presenting a weak piece as strong) and negative bluffing (the reverse). They also analyse deployment and the material-versus-information trade-off, explicitly in human-interpretive terms. — [Perolat et al., arXiv 2206.15378 (Science 2022)](https://arxiv.org/pdf/2206.15378)
- These are qualitative case studies of observed play. They do not test quantitatively whether the network represents opponent piece identities or "intends" to deceive. — [arXiv 2206.15378](https://arxiv.org/pdf/2206.15378)

**Mahjong**
- **[UNVERIFIED, from memory]** Suphx (Li et al., arXiv 2003.13590, 2020) uses "oracle guiding": it trains first with perfect information visible and gradually drops it, plus global reward prediction and run-time policy adaptation. The paper reports 10 dan on Tenhou, which the survey below confirms. I recall no interpretability analysis of what the network infers about hidden tiles. — [Self-play survey mentioning Suphx 10 dan, arXiv 2408.01072](https://arxiv.org/pdf/2408.01072)

**Bridge**
- NukkAI's NooK beat 8 world champions in 67 of 80 sets (800 deals) at a two-day Paris event. The format was card play only, with bidding omitted. — [Imperial College news](https://www.imperial.ac.uk/news/235238/ai-based-imperial-research-beats-world/); [The Batch](https://www.deeplearning.ai/the-batch/bridge-to-explainable-ai)
- NooK is presented as a neurosymbolic "white box" built on probabilistic inductive logic programming, so its explanations come from the symbolic rules. — [Imperial College news](https://www.imperial.ac.uk/news/235238/ai-based-imperial-research-beats-world/); [Freethink](https://www.freethink.com/hard-tech/neurosymbolic-ai). The event date is reported elsewhere as March 2022 **[UNVERIFIED in this pass]**.
- Elicitation of a black-box bridge model (related NukkAI/academic work). — [arXiv 2005.01633](https://arxiv.org/pdf/2005.01633)

**StarCraft/Dota**
- Not covered in this pass. I found no source. See Gaps.

### Inferences
- Corvid could be the first chance-plus-hidden-information agent studied with internal (probing/causal) interpretability rather than behavioural description. The flagship agents in backgammon, poker, Mahjong, and Stratego have only author-written behaviour narratives.
- GNUbg's luck analysis is the obvious precedent and baseline for Corvid's per-draw luck estimate. Corvid's version (value under the actual draw minus the mean over resampled draws) is essentially the same quantity, GNUbg's luck = E[value after roll] − value before, computed with a learned value net. The novelty must lie elsewhere, for example in validating it, or in using it inside explanations.

### Gaps
- I could not open Tesauro's 1992 or 1995 papers, so the specific hidden-unit claims are unverified.
- I found no work on the internals of the GNUbg or XG nets.
- I did not verify the Suphx details or the Pluribus behaviour claims.
- Not searched: StarCraft (AlphaStar) and Dota (OpenAI Five) hidden-information analyses. OpenAI Five's paper did include some probing-style analysis of win-probability and of what the agents predict **[UNVERIFIED, from memory]**.

## Q2. Belief/world-state probing: do networks encode hidden state or opponent beliefs?

### Takeaway
Probing for hidden information in game agents is very thin. The one direct hit is a 2026 Indian Rummy preprint (IRumAI), where a linear probe recovers the opponent's hand above a card-counting baseline. Most imperfect-information agents instead add explicit belief or oracle heads, which is what Corvid's particle filter is. Whether the trunk itself encodes the unseen pool or the opponent's rack is an open, directly testable question.

### Cited Findings
- IRumAI (Indian Rummy, V. Mohan, arXiv 2606.21975, 20 June 2026): the abstract states that "linear probing shows the network implicitly models the opponent's hidden hand from public interactions". — [arXiv 2606.21975](https://arxiv.org/abs/2606.21975)
- **[snippet-only]** The probe was fit on frozen 256-dimensional trunk activations to predict the opponent's 52-dimensional hand. It reached AUC-ROC 0.744 and top-13 recall 47.2%, beating a card-counting baseline, and the authors attribute the signal to pick and discard history. — [arXiv 2606.21975](https://arxiv.org/pdf/2606.21975)
- Card-game agents in DouDiZhu and Big 2 often train explicit auxiliary opponent-hand predictors and feed them as features. That is a design choice, not a post-hoc probe. — [ScienceDirect, Deep Monte-Carlo improvement](https://www.sciencedirect.com/science/article/abs/pii/S1568494624003193); [Big 2 self-play, arXiv 2605.28863](https://arxiv.org/pdf/2605.28863)
- Learning imperfect-information play by imitating an oracle planner is another explicit-oracle design. — [arXiv 2012.12186](https://arxiv.org/pdf/2012.12186)
- Frozen-embedding linear probes have been used to predict payoffs between policies in Liar's Dice, not hidden state. — [arXiv 2607.01498](https://arxiv.org/pdf/2607.01498)
- An auditing study of belief-conditioned LLM agents in hidden-information social-deduction games shows that belief auditing is being studied for LLM agents. — [arXiv 2607.10814](https://arxiv.org/pdf/2607.10814)
- **[UNVERIFIED, from memory; standard references]** Perfect-information precedents to adapt:
  - Othello-GPT: emergent board-state world model, shown by nonlinear probes and causal interventions on probe directions (Li et al., ICLR 2023, arXiv 2210.13382).
  - Nanda et al.'s follow-up shows the board is linearly decodable as "mine/theirs".
  - AlphaZero chess concept probing (McGrath et al., PNAS 2022, arXiv 2111.09259).
  - Theory-of-mind probing in RL: "Machine Theory of Mind" (Rabinowitz et al., ICML 2018) is a ToMnet architecture, not a probe of a game agent.

### Inferences
- Corvid has an unusually clean ground truth for hidden-information probing. The unseen-tile multiset is exactly computable from public information (tile distribution minus board minus own rack). The opponent's actual rack is known in self-play logs, and the particle-filter belief gives a Bayesian reference.

  This allows a three-way probe design that separates three levels of encoding:
  - (a) public bookkeeping: does the trunk encode the unseen-pool counts?
  - (b) Bayesian inference beyond counting: does the trunk predict the opponent's rack better than the uniform-from-pool baseline, as IRumAI's top-k gain over card counting does?
  - (c) alignment with the particle filter: probe vs PF belief, KL or correlation.

  Causal interventions in the Othello-GPT style, editing the pool direction and checking whether the Q-values of moves that depend on a specific tile shift, would go beyond IRumAI.
- A key control: the opponent's last play reveals its leave preferences. Probes should be compared against a baseline that uses only the unseen pool, to isolate inference drawn from opponent behaviour.

### Gaps
- I found no hidden-information probing of poker, Stratego, or Mahjong agents.
- I did not verify IRumAI's full experimental details beyond the abstract and a search snippet.
- No Scrabble-specific probing work found.

## Q3. Explaining decisions under uncertainty: value decomposition, counterfactuals in stochastic MDPs, luck vs skill, Shapley over chance

### Takeaway
The tools exist separately but have not been combined for game agents:
- reward/value decomposition (Juozapaitis et al. 2019)
- counterfactual explanations for RL, which mostly ignore stochasticity
- engine luck accounting (GNUbg, and Thomas's Scrabble variance decomposition)
- a new causal Shapley credit-assignment line that explicitly separates skill from luck

Explaining a choice whose value depends on future draws, such as a leave versus points trade-off, is an open problem.

### Cited Findings
- Reward decomposition (Juozapaitis, Koul, Fern, Erwig, Doshi-Velez, IJCAI 2019 XAI workshop) splits reward into semantic types and learns decomposed Q-values with a convergent off-policy variant. It introduces Reward Difference Explanations (RDX) and "minimal sufficient explanations" for why action A beats B. — [Survey of Explainable RL, arXiv 2202.08434](https://arxiv.org/pdf/2202.08434); [Integrating policy summaries with reward decomposition, arXiv 2210.11825](https://arxiv.org/pdf/2210.11825)
- Reward decomposition gives one-step, local explanations. A hierarchical-goals extension addresses this. — [Neural Computing & Applications 2022](https://link.springer.com/article/10.1007/s00521-022-07280-8)
- User study (Anderson et al., IJCAI 2019, 124 participants): only the combination of saliency maps and reward bars significantly improved users' mental-model scores over control. — [IJCAI 2019 proceedings](https://www.ijcai.org/proceedings/2019/184)
- Temporal policy decomposition explains RL actions through the expected future outcomes over time. This is relevant for "value now vs later". — [arXiv 2501.03902](https://arxiv.org/pdf/2501.03902)
- A survey of counterfactual explanations for RL says they should account for stochastic environments and external events. Current methods mostly treat state features as causes, and the survey links counterfactual explanation to credit assignment. — [Gajcin & Dusparic, arXiv 2210.11846](https://arxiv.org/pdf/2210.11846)
- Counterfactual Shapley Values for RL treat state features as players to answer "why A instead of B". They do not separate luck. — [arXiv 2408.02529](https://arxiv.org/pdf/2408.02529)
- Counterfactual Shapley Credit Assignment (φ-value, grounded in structural causal models) explicitly targets splitting credit between agent skill and environmental randomness. **[snippet-only]** It reports beating 9 baselines on tabular "SkillLuck" tasks, and deep-RL scalability is open. — [arXiv 2607.16999](https://arxiv.org/abs/2607.16999); [causalai.net r148](https://causalai.net/r148.pdf)
- Shapley-based responsibility attribution in probabilistic multi-agent systems was published at IJCAI 2026. — [IJCAI 2026 proceedings](https://ijcai.org/proceedings/2026/33)
- Backgammon variance reduction subtracts estimated luck from rollout outcomes, giving a 2.3× smaller standard error in one self-play test. Poor evaluators can increase variance, so it reduces variance rather than eliminating it. — [Montgomery, "Variance Reduction"](https://bkgm.com/articles/GOL/Feb00/var.htm); [Zare, "Hedging Toward Skill"](https://www.bkgm.com/articles/Zare/HedgingTowardSkill.html)
- GNUbg's luck-adjusted result is recommended as less biased than raw error rates, which can favour the analysing bot. — [GNUbg manual](https://www.gnu.org/software/gnubg/manual/html_node/Overall-rating.html)
- Scrabble-specific: Andrew C. Thomas (arXiv 1107.2456, 2011, stat.AP), "Variance Decomposition and Replication in Scrabble: When You Can Blame Your Tiles?"
  - Proposes replicated tile sequences across matches.
  - In simulations, tile-order variance is comparable to the variance from board letter patterns.
  - Estimates the effect of individual tiles by where they fall in the seed.
  - [arXiv 1107.2456](https://arxiv.org/abs/1107.2456)

### Inferences
- Corvid's heads map naturally onto a decomposition: Q = immediate score + Δ(expected future margin). The future term can be further split into a leave contribution and a board/opening contribution, using counterfactual leaves or boards evaluated by the value head. That would give "reward-decomposition-style" bars without retraining with decomposed rewards.
- The per-draw luck estimate is a Monte-Carlo control variate in the backgammon variance-reduction sense. A paper can validate it in two ways:
  - (i) Show that luck-adjusted outcomes reduce variance in self-play skill estimates, using Thomas-style replicated seeds as a gold standard.
  - (ii) Check bias via the evaluator-quality caveat from the backgammon literature.
- Distinguish explicitly between three kinds of explanation:
  - "decision quality given information": equity loss vs best move under the agent's belief
  - "outcome luck": draw luck plus opponent-rack luck
  - "information luck": the value of the opponent's actual rack vs the belief-averaged value

  The third is specific to hidden information and is not handled by GNUbg-style luck, since backgammon has perfect information.

### Gaps
- I found no work applying reward decomposition or counterfactual explanations to a chance-heavy board game agent.
- I did not read the full Thomas paper, so its variance shares are not reported here.
- I did not verify φ-value results beyond the snippet.

## Q4. Explainable AI for Scrabble specifically

### Takeaway
Scrabble engine "explanations" are de facto equity = score + leave value, plus simulation win% and spread tables (Maven, Quackle, and Macondo by inference). There is no peer-reviewed XAI work on Scrabble agents. The adjacent academic work covers luck variance (Thomas 2011) and opponent modelling over hidden racks (Richards & Amir, IJCAI 2007).

### Cited Findings
- Maven (Sheppard, AIJ 134, 2002) combines static evaluation (score + rack-leave heuristics) with simulation. Simulation gives a whole-position evaluation that folds in the racks left at the end. — [Sheppard, "World-championship-caliber Scrabble", AIJ 2002](https://www.sciencedirect.com/science/article/pii/S0004370201001667/pdf?md5=97f0572f154b560b8d92a43228aed071&pid=1-s2.0-S0004370201001667-main.pdf)
- Quackle's strength came from "superleaves", self-play-learned values for every 1–6 tile leave. An engine developer argues that constant leave values (not conditioned on board or bag) remain a weakness, and that Scrabble is "nowhere close to solved". This is a blog post by a practitioner, a secondary source. — [Medium, "Scrabble is nowhere close to a solved game"](https://medium.com/@14domino/scrabble-is-nowhere-close-to-a-solved-game-6628ec9f5ab0)
- Opponent modelling in Scrabble: Richards & Amir (IJCAI 2007) infer the opponent's likely rack from their play, which is Bayesian inference over the hidden rack. This is the direct precedent for Corvid's particle filter. — [IJCAI 2007](https://www.ijcai.org/Proceedings/07/Papers/239.pdf)
- A teaching engine (warin.me) ranks moves with a linear policy over visible features (score, hook risk, setup, anchor denial, rack leave). This is interpretable by design. It is a hobby/teaching tool, not a research paper. — [warin.me Scrabble lab](http://warin.me/pages/scrabble-lab.php?lang=en)
- Luck vs tile draws in Scrabble: Thomas 2011 (see Q3). — [arXiv 1107.2456](https://arxiv.org/abs/1107.2456)
- MS thesis: a Scrabble AI built on Maven/Quackle techniques. — [SJSU ScholarWorks](https://scholarworks.sjsu.edu/cgi/viewcontent.cgi?article=1574&context=etd_projects)

### Inferences
- The natural human-facing explanation vocabulary already exists in the Scrabble community: equity, leave, valuation, sim win%, spread, "fishing", "setups", "opening triple lanes". A Corvid explanation paper can test whether the network's internal value heads align with these concepts, via concept probes in the McGrath-for-chess style. Examples: leave quality, bag-empty endgame state, opponent bingo-probability lanes.
- Explaining "why fish / why exchange" is the canonical draw-dependent decision. Corvid's resampled-draw machinery gives a natural explanation: the distribution of next-turn values over draws, compared across moves.

### Gaps
- No paper evaluates explanations of Scrabble engine moves with users.
- I did not check Macondo/Woogles docs or MAVEN's later papers for explanation features.

## Q5. Open problems listed by XAI-in-games surveys and workshops

### Takeaway
I found no dedicated 2020–2026 survey of "XAI in games" with a list of open problems for stochastic or hidden-information settings. Existing lists come from:
- general XAI and explainable-RL surveys: no shared definitions, no standard evaluation, local vs global explanations
- game workshop reports: the GameTable working group on explainable search and RL, AIHGI 2025
- RL counterfactual surveys: stochasticity unaddressed

Imperfect-information and chance-specific open problems are mostly undocumented. That itself is a contribution opportunity.

### Cited Findings
- The GameTable Working Group 1 report (ICGA Journal 2024) lists explainable search and RL as a discussion topic. It notes that general agents for imperfect-information games lag far behind perfect-information ones. — [Soemers et al., ICGA J. 2024, doi 10.3233/ICG-240251](https://doi.org/10.3233/ICG-240251)
- A 2025 workshop on AI for human-game interaction calls for explainable, inclusive, value-sensitive AI in games. — [CEUR-WS Vol-4097 preface](https://ceur-ws.org/Vol-4097/preface.pdf)
- A DiGRA paper names interactivity of explanation interfaces as a critical open problem and proposes games as explanation interfaces. — [DiGRA, "Can Games Be AI Explanations?"](https://dl.digra.org/index.php/dl/article/download/2234/2231/2249)
- An explainable RL survey (JAIR, 2024 cutoff) covers targets, methods, and needs. — [arXiv 2507.12599](https://arxiv.org/pdf/2507.12599)
- An earlier RL XAI survey: [arXiv 2202.08434](https://arxiv.org/pdf/2202.08434). The deep RL explainability review is at [arXiv 2008.06693](https://arxiv.org/pdf/2008.06693).
- A general XAI meta-survey lists challenges including the lack of standard evaluation metrics and the accuracy-interpretability trade-off. — [arXiv 2111.06420](https://arxiv.org/pdf/2111.06420); [MDPI Algorithms 18(9):556, 2025](https://mdpi.com/1999-4893/18/9/556)
- The RL counterfactual survey says current methods neglect stochasticity and external events, which is an explicit open problem. — [arXiv 2210.11846](https://arxiv.org/pdf/2210.11846)
- A Card-game AI survey (DouDiZhu) lists generalization, inference efficiency, and standardized evaluation as open problems. It does not mention explainability, so XAI is absent from that agenda. — [TechRxiv survey](https://www.techrxiv.org/doi/pdf/10.36227/techrxiv.177281409.97588134/v1)
- DeepNash's bluffing claims are qualitative, and quantitative tests of deception remain open. — [arXiv 2206.15378](https://arxiv.org/pdf/2206.15378)

### Inferences (open problems tailored to Corvid; synthesized, not cited)
1. **Hidden-state encoding:** Does a self-play value/Q network represent the unseen pool and the opponent's rack beyond public counting? How does that compare with an explicit Bayesian belief (the PF)? Is any such representation causally used? Prior work stops at linear decodability (IRumAI).
2. **Explaining draw-dependent value:** How should a move be explained when its advantage only appears in expectation over future draws, such as leave vs points, fishing, or exchange? The candidate approach is distributional or counterfactual-draw explanations, which current RL counterfactual methods do not support.
3. **Skill vs luck in explanations:** Separate decision error (equity loss under the agent's information) from draw luck and from information luck (the opponent's actual rack vs belief). Validate the luck estimator: bias when the evaluator is imperfect, and variance reduction on replicated seeds (Thomas 2011; GNUbg).
4. **Faithfulness and evaluation:** No standard metric exists for explanation faithfulness in stochastic games. Possible ground truths are causal tests against heads or simulation, and agreement with long simulations (Maven/Quackle-style sims as a reference).
5. **Opponent modelling explanations:** Does the agent's play adapt to inferred opponent leaves (Richards & Amir 2007), and can explanations cite that inference ("they likely kept S/blank, so block the lane")?
6. **Human-facing evaluation:** Do Scrabble players learn from such explanations? The user-study methodology could follow Anderson et al. 2019.

### Gaps
- Not searched: the XAIG workshop series (AIIDE) and the Zhu et al. "Explainable AI for designers" game XAI paper (CIG 2018) **[UNVERIFIED that these list relevant open problems]**.
- No StarCraft or Dota material was gathered.

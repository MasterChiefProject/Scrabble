#!/usr/bin/env bash
# Mid-game lookahead with Bayesian shrinkage toward the network's own estimates
# (search.crn_shrink_tau, after D showed plain few-sample lookahead picks lucky moves).
# td4 it85, CRN at every position (6 candidates x 16 shared worlds, 2 plies, Q-agent
# replies, leaves in points), exact endgame; vs Quackle championship 500 games
# seed 30000. Bar: 45.5% (no search). Starts after runs/preend_test.sh finishes.
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
while pgrep -f "[p]reend_test.sh" > /dev/null; do sleep 60; done
T=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
S="--set search.root_selection=crn --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0 --set search.crn_reply=q --set search.crn_leaf=qraw --set search.crn_candidates=6 --set search.crn_plies=2 --set search.simulations=96 --set search.endgame_playout=true --set search.endgame_replies=2"
for tau in 5; do
  echo "td4-it85 crn-shrink tau=$tau 6x16 + endgame vs quackle-sim 20s $(python evaluate.py --checkpoint $T $S --set search.crn_shrink_tau=$tau --opponents quackle-sim --quackle-seconds 20 --games 500 --seed 30000 --workers 8 --output runs/vs-sim.jsonl 2>> runs/vs-sim.err | grep ' win ')" >> runs/vs-sim.txt
done

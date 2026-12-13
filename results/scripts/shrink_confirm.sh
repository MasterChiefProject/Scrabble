#!/usr/bin/env bash
# Confirmation of the only search with a positive point estimate vs Quackle's
# championship player: td4 it85 + CRN-shrink (tau 5, 6x16, every move) + endgame,
# 1000 new games (seed 31000; the first 500 were seed 30000: 47.5%). Bar: 45.5%.
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
T=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
S="--set search.root_selection=crn --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0 --set search.crn_reply=q --set search.crn_leaf=qraw --set search.crn_candidates=6 --set search.crn_plies=2 --set search.simulations=96 --set search.endgame_playout=true --set search.endgame_replies=2 --set search.crn_shrink_tau=5"
echo "td4-it85 crn-shrink tau=5 confirm vs quackle-sim 20s seed31000 $(python evaluate.py --checkpoint $T $S --opponents quackle-sim --quackle-seconds 20 --games 1000 --seed 31000 --workers 24 --output runs/vs-sim.jsonl 2>> runs/vs-sim.err | grep ' win ')" >> runs/vs-sim.txt

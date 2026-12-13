#!/usr/bin/env bash
# Paired, sharper check of the shrinkage lookahead: td4 it85 with CRN-shrink (tau 5,
# 6x16, every position) + exact endgame vs Quackle STATIC, 1000 games on E's deals
# (seed 7000). Same deals, no search: +8.6 (53.5%); 16 candidates + endgame +
# 2-ply pre-endgame lookahead: +14.0 (56.1%).
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
T=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
S="--set search.root_selection=crn --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0 --set search.crn_reply=q --set search.crn_leaf=qraw --set search.crn_candidates=6 --set search.crn_plies=2 --set search.simulations=96 --set search.endgame_playout=true --set search.endgame_replies=2"
echo "td4-it85 crn-shrink tau=5 6x16 + endgame vs static seed7000 $(python evaluate.py --checkpoint $T $S --set search.crn_shrink_tau=5 --opponents quackle --games 1000 --seed 7000 --workers 8 --output runs/checks.jsonl 2>> runs/vs-sim.err | grep ' win ')" >> runs/vs-sim.txt

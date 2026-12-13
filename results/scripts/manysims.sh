#!/usr/bin/env bash
# The many-simulation test (after the 11x faster search: C++ movegen + shortlist,
# lockstep rollouts batched on the GPU): td4 it85 + CRN-shrink with 8 candidates x 48
# shared worlds = 384 simulations per move (was 6 x 16 = 96: 47.5%), + exact endgame,
# vs Quackle's championship player, 500 games seed 30000 (same deals). Bar: 45.5%.
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
T=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
S="--set search.root_selection=crn --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0 --set search.crn_reply=q --set search.crn_leaf=qraw --set search.crn_plies=2 --set search.endgame_playout=true --set search.endgame_replies=2 --set search.crn_shrink_tau=5 --set search.movegen=quackle"
echo "td4-it85 crn-shrink 8x48=384 sims + endgame vs quackle-sim 20s seed30000 $(python evaluate.py --checkpoint $T $S --set search.crn_candidates=8 --set search.simulations=384 --worker-device cuda --opponents quackle-sim --quackle-seconds 20 --games 500 --seed 30000 --workers 16 --output runs/vs-sim.jsonl 2>> runs/vs-sim.err | grep ' win ')" >> runs/vs-sim.txt

#!/usr/bin/env bash
# Sampled pre-endgame solver for 2-6 tiles in the bag (32 common samples, 10 candidates,
# opponent worst of 4 replies, Q agent to the end, ranked by win rate) on top of the exact
# 1-tile solver + endgame. Same 1000 championship games as the 1-tile result (seed 30000: 48.7%).
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
T=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
S="--set search.root_selection=q --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0 --set search.endgame_playout=true --set search.endgame_replies=2 --set search.movegen=quackle --set search.peg_one=true --set search.peg_candidates=10 --set search.peg_replies=4 --set search.peg_max_bag=1 --set search.peg_sample_bag=6 --set search.peg_samples=32"
echo "td4-it85 endgame + exact 1-tile + SAMPLED 2-6 tile peg vs quackle-sim 20s seed30000 $(python evaluate.py --checkpoint $T $S --worker-device cuda --opponents quackle-sim --quackle-seconds 20 --games 1000 --seed 30000 --workers 10 --output runs/peg6.jsonl 2>> runs/peg6.err | grep ' win ')" >> runs/vs-sim.txt

#!/usr/bin/env bash
# Paired test of 2-tile pre-endgame solving (peg_max_bag 2) vs 1-tile only, on the same
# 2000 deterministic deals vs Quackle STATIC (seed 40000). peg 1-tile arm: 53.9% +7.5;
# no peg: 53.4% +6.6. Then vs championship, 1000 games seed 30000 (1-tile: 48.7%).
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
T=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
S="--set search.root_selection=q --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0 --set search.endgame_playout=true --set search.endgame_replies=2 --set search.movegen=quackle --set search.peg_one=true --set search.peg_candidates=10 --set search.peg_replies=4 --set search.peg_max_bag=2"
echo "td4-it85 endgame + peg 2-tile vs static seed40000 $(python evaluate.py --checkpoint $T $S --worker-device cuda --opponents quackle --games 2000 --seed 40000 --workers 16 --output runs/peg-paired-2.jsonl 2>> runs/vs-sim.err | grep ' win ')" >> runs/vs-sim.txt
echo "td4-it85 endgame + peg 2-tile vs quackle-sim 20s seed30000 $(python evaluate.py --checkpoint $T $S --worker-device cuda --opponents quackle-sim --quackle-seconds 20 --games 1000 --seed 30000 --workers 16 --output runs/vs-sim.jsonl 2>> runs/vs-sim.err | grep ' win ')" >> runs/vs-sim.txt

#!/usr/bin/env bash
# A/B CONTROL for runs/peg_test.sh: identical but without the 1-tile pre-endgame solver.
# last tile, opponent's worst-for-us of 4 replies, Q-agent playouts, pick by win rate)
# + exact endgame search, on td4 it85 (1-ply Q agent elsewhere), vs Quackle's
# championship player, 1000 games seed 30000. Bar: 45.5% (500 games, no search).
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
T=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
S="--set search.root_selection=q --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0 --set search.endgame_playout=true --set search.endgame_replies=2 --set search.movegen=quackle"
echo "td4-it85 endgame only (A/B control for peg) vs quackle-sim 20s seed30000 $(python evaluate.py --checkpoint $T $S --worker-device cuda --opponents quackle-sim --quackle-seconds 20 --games 1000 --seed 30000 --workers 16 --output runs/vs-sim.jsonl 2>> runs/vs-sim.err | grep ' win ')" >> runs/vs-sim.txt

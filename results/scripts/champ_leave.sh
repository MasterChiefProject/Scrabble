#!/usr/bin/env bash
# Leave bonus 0.5 (static: 55.1% +10.4 vs baseline 53.9% +7.5, paired) vs championship, the same
# 4000 fresh deals as Evidence 1 (seed 50000: 46.1%, -0.6).
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
T=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
S="--set search.root_selection=q --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0 --set search.endgame_playout=true --set search.endgame_replies=2 --set search.movegen=quackle --set search.peg_one=true --set search.peg_candidates=10 --set search.peg_replies=4 --set search.peg_max_bag=1"
echo "td4-it85 endgame + peg + LEAVE 0.5 vs quackle-sim 20s seed50000 $(python evaluate.py --checkpoint $T $S --set search.q_leave_bonus=0.5 --worker-device cuda --opponents quackle-sim --quackle-seconds 20 --games 4000 --seed 50000 --workers 20 --output runs/champ-leave.jsonl 2>> runs/champ-leave.err | grep ' win ')" >> runs/vs-sim.txt

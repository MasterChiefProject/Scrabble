#!/usr/bin/env bash
# Mid-game diagnostic: we take points over leave. Add lambda * Quackle's static leave value
# to the Q agent's root score (bag >= 7). Baseline, same deals: endgame + 1-tile peg vs static
# seed40000 53.9% +7.5.
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
T=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
S="--set search.root_selection=q --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0 --set search.endgame_playout=true --set search.endgame_replies=2 --set search.movegen=quackle --set search.peg_one=true --set search.peg_candidates=10 --set search.peg_replies=4 --set search.peg_max_bag=1"
for L in 0.5 1.0; do
echo "td4-it85 endgame + peg + LEAVE $L vs static seed40000 $(python evaluate.py --checkpoint $T $S --set search.q_leave_bonus=$L --worker-device cuda --opponents quackle --games 2000 --seed 40000 --workers 24 --output runs/leave.jsonl 2>> runs/leave.err | grep ' win ')" >> runs/vs-sim.txt
done

#!/usr/bin/env bash
# Fresh-seed confirmation (seed 20000, never used before): td4 it85 (prior+Q, 16
# candidates, no search) and the warm start (its starting point) vs Quackle's
# static player, 4000 games each on the same deals.
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
T=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
W=runs/warm-pretrain-local/checkpoints/pretrained.pt
OUT=runs/confirm-fresh.txt
echo "=== fresh seed 20000, 4000 games vs Quackle static" >> $OUT
echo "td4-it85 prior+Q $(python evaluate.py --checkpoint $T --set search.root_selection=q --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0 --opponents quackle --games 4000 --seed 20000 --workers 8 --output runs/confirm-fresh.jsonl 2>&1 | grep 'vs quackle  ')" >> $OUT
echo "warm raw         $(python evaluate.py --checkpoint $W --set search.root_selection=puct --set search.simulations=1 --opponents quackle --games 4000 --seed 20000 --workers 8 --output runs/confirm-fresh.jsonl 2>&1 | grep 'vs quackle  ')" >> $OUT

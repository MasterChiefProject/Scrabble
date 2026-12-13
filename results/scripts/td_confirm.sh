#!/usr/bin/env bash
# 1000-game confirmation (fresh seed 7000) of the TD Q agent vs the warm-start raw policy.
set -u
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
OUT=runs/td-confirm.txt
R=$(ls -d runs/td-q-2026* | head -1)/checkpoints
ev() { tag="$1"; shift; python evaluate.py "$@" --set search.root_noise_fraction=0 --opponents quackle --games 1000 --seed 7000 --workers 24 --output runs/td-confirm.jsonl 2>&1 | grep "vs quackle  " | sed "s/^/$tag /" >> $OUT; }
ev warm-raw    --checkpoint runs/warm-pretrain-local/checkpoints/pretrained.pt --set search.simulations=1 --set search.root_selection=puct
ev it100-prior1 --checkpoint $R/iteration_0100.pt --set search.root_selection=q --set search.q_prior_weight=1.0
ev it100-pureQ  --checkpoint $R/iteration_0100.pt --set search.root_selection=q --set search.q_prior_weight=0.0
ev it50-prior1  --checkpoint $R/iteration_0050.pt --set search.root_selection=q --set search.q_prior_weight=1.0
ev warm-puct32 --checkpoint runs/warm-pretrain-local/checkpoints/pretrained.pt --set search.simulations=32 --set search.root_selection=puct
echo done >> $OUT

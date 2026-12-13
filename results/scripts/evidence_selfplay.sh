#!/usr/bin/env bash
# Evidence 2: the self-play gain on 4000 FRESH deals (seed 60000, never used) vs Quackle's
# static player, networks only (no search): the imitation start (warm), td4 it85 (best
# self-play network) and the long run's latest checkpoint. Same deals for all three.
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
OUT=runs/evidence.txt
W=runs/warm-pretrain-local/checkpoints/pretrained.pt
T4=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
L=$(ls runs/long-2026*/checkpoints/iteration_00*.pt | tail -1)
QS="--set search.root_selection=q --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0"
ev() { python evaluate.py "$@" --opponents quackle --games 4000 --seed 60000 --workers 8 --output runs/evidence.jsonl 2>> runs/evidence.err | grep ' win '; }
echo "=== Evidence 2: fresh deals seed 60000, 4000 games each vs Quackle static, no search ($(date -u +%F))" >> $OUT
echo "warm (imitation only)        $(ev --checkpoint $W --set search.root_selection=puct --set search.simulations=1)" >> $OUT
echo "td4 it85 (self-play)         $(ev --checkpoint $T4 $QS)" >> $OUT
echo "long $(basename $L .pt) (self-play)  $(ev --checkpoint $L $QS)" >> $OUT

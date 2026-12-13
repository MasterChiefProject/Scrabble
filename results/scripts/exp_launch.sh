#!/usr/bin/env bash
# Three 30-iteration warm-start experiments run side by side (10 workers each).
set -u
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
COMMON="--config configs/warm.yaml --set init_from=runs/warm-pretrain-local/checkpoints/pretrained.pt --set iterations=30 --set selfplay.workers=10 --set runtime.threads=2 --set evaluation.every=10"
python train.py $COMMON --set name=expA-gumbel --set search.root_selection=gumbel \
  --set arena.every=10 > runs/expA-gumbel.log 2>&1 &
python train.py $COMMON --set name=expB-lr1e4-gate --set training.learning_rate=0.0001 \
  --set arena.mode=gate > runs/expB-lr1e4-gate.log 2>&1 &
python train.py $COMMON --set name=expC-gumbel-lr1e4-gate --set search.root_selection=gumbel \
  --set training.learning_rate=0.0001 --set arena.mode=gate > runs/expC-gumbel-lr1e4-gate.log 2>&1 &
wait
echo ALL DONE

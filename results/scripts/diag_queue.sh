#!/usr/bin/env bash
# Diagnostic evaluations vs Quackle static (200 games, seed 5000, paired seats).
set -u
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
OUT=runs/diag-eval.jsonl
ev() { tag="$1"; shift; echo "=== $tag $(date +%T)"; python evaluate.py "$@" --opponents quackle --games 200 --seed 5000 --workers 31 --output $OUT 2>&1 | grep "vs quackle  " | sed "s/^/$tag /"; }
PRE=runs/warm-pretrain-local/checkpoints/pretrained.pt
RUN=runs/warm-20261125-233558/checkpoints
ev "pre-sims1"   --checkpoint $PRE --set search.simulations=1
ev "pre-sims128" --checkpoint $PRE --set search.simulations=128
ev "it10-sims32" --checkpoint $RUN/iteration_0010.pt
ev "it30-sims32" --checkpoint $RUN/iteration_0030.pt
ev "it60-sims32" --checkpoint $RUN/iteration_0060.pt
ev "it90-sims1"  --checkpoint $RUN/iteration_0090.pt --set search.simulations=1
echo DONE

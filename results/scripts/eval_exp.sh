#!/usr/bin/env bash
# Usage: eval_exp.sh <run-dir> <workers>  — waits for the run to finish, then
# evaluates its final network vs Quackle with search (32 sims) and as a raw policy.
set -u
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
RUN="$1"; W="$2"; TAG=$(basename "$RUN")
until [ -f "$RUN/checkpoints/iteration_0030.pt" ] && ! pgrep -f "name=${TAG%-2026*}" >/dev/null; do sleep 30; done
CPS=("$RUN/checkpoints/iteration_0030.pt"); [ "${3:-}" = gated ] && CPS+=("$RUN")
for cp in "${CPS[@]}"; do
  for sims in 32 1; do
    label="$TAG $( [ "$cp" = "$RUN" ] && echo best || echo final ) sims$sims"
    python evaluate.py --checkpoint "$cp" --set search.simulations=$sims --set search.root_selection=puct \
      --opponents quackle --games 200 --seed 5000 --workers $W --output runs/exp-quackle.jsonl 2>&1 \
      | grep "vs quackle  " | sed "s|^|$label |"
  done
done

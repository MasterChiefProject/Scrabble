#!/usr/bin/env bash
# Evaluates every 5-iteration checkpoint of the td-q run vs Quackle as it appears
# (200 games, seed 5000): the Q agent (prior + Q) and the pure-Q agent (prior weight 0).
# Stops after iteration 100 or when the training log reports an exit.
set -u
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
OUT=runs/td-q-quackle.txt
done_list=" "
while :; do
  RUN=$(ls -d runs/td-q-2026* 2>/dev/null | head -1)
  if [ -n "$RUN" ]; then
    for cp in $(ls "$RUN"/checkpoints/iteration_*.pt 2>/dev/null); do
      it=$(basename "$cp" .pt | sed 's/iteration_0*//')
      case "$done_list" in *" $it "*) continue;; esac
      [ $((it % 10)) -eq 0 ] || [ "$it" -eq 5 ] || { done_list="$done_list$it "; continue; }
      for w in 1.0 0.0; do
        python evaluate.py --checkpoint "$cp" --set search.root_selection=q \
          --set search.q_prior_weight=$w --opponents quackle --games 200 --seed 5000 \
          --workers 8 --output runs/td-q-quackle.jsonl 2>&1 | grep "vs quackle  " \
          | sed "s/^/it$it prior$w /" >> $OUT
      done
      done_list="$done_list$it "
    done
  fi
  grep -q "train exit" runs/td-q-launch.out 2>/dev/null && [ -z "$(ls "$RUN"/checkpoints/iteration_*.pt 2>/dev/null | while read c; do i=$(basename $c .pt | sed 's/iteration_0*//'); case "$done_list" in *" $i "*) ;; *) echo x;; esac; done)" ] && break
  sleep 60
done
echo "watch done" >> $OUT

#!/usr/bin/env bash
# Generic checkpoint watcher: evaluates a run's checkpoints vs Quackle as they appear,
# for the Q agent (prior weight 1) and the pure-Q agent (prior weight 0).
#   watch_eval.sh RUN_GLOB LAUNCH_OUT OUT_FILE EVERY GAMES SEED [EXTRA_ITERS]
# Evaluates iterations divisible by EVERY (plus the space-separated EXTRA_ITERS).
# A checkpoint is only read once it is >= 60 s old (no half-written files), an
# evaluation without a result line is retried on the next pass (at most 3 times),
# and iterations already present in OUT_FILE are skipped. Stops once LAUNCH_OUT
# reports "train exit" and every eligible checkpoint is done.
set -u
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
RUN_GLOB=$1; LAUNCH_OUT=$2; OUT=$3; EVERY=$4; GAMES=$5; SEED=$6; EXTRA=" ${7:-} "
declare -A tries
done_it() { grep -q "^it$1 prior$2 " "$OUT" 2>/dev/null; }
pending() {
  local run cp it
  run=$(ls -d $RUN_GLOB 2>/dev/null | head -1)
  [ -n "$run" ] || return 0
  for cp in $(ls "$run"/checkpoints/iteration_*.pt 2>/dev/null); do
    it=$(basename "$cp" .pt | sed 's/iteration_0*//')
    [ $((it % EVERY)) -eq 0 ] || case "$EXTRA" in *" $it "*) ;; *) continue;; esac
    for w in 1.0 0.0; do
      done_it "$it" "$w" && continue
      [ "${tries[$it-$w]:-0}" -ge 3 ] && continue
      echo "$cp $it $w"
    done
  done
}
while :; do
  while read -r cp it w; do
    [ -n "$cp" ] || continue
    [ $(( $(date +%s) - $(stat -c %Y "$cp") )) -ge 60 ] || continue
    tries[$it-$w]=$(( ${tries[$it-$w]:-0} + 1 ))
    line=$(python evaluate.py --checkpoint "$cp" --set search.root_selection=q \
      --set search.q_prior_weight=$w --opponents quackle --games "$GAMES" --seed "$SEED" \
      --workers 8 --output "${OUT%.txt}.jsonl" 2>&1 | grep "vs quackle  ")
    if [ -n "$line" ]; then echo "it$it prior$w $line" >> "$OUT"
    else echo "$(date +%T) it$it prior$w evaluation failed (try ${tries[$it-$w]})" >&2; fi
  done < <(pending)
  if grep -q "train exit" "$LAUNCH_OUT" 2>/dev/null; then
    left=$(pending | while read -r cp it w; do [ "${tries[$it-$w]:-0}" -lt 3 ] && echo x; done)
    [ -z "$left" ] && break
  fi
  sleep 60
done
echo "watch done" >> "$OUT"

#!/usr/bin/env bash
# td6 checks once iterations 5 and 10 are saved: static Quackle 1000 games seed 7000
# picking by win probability and by points; at 10 also championship Quackle 500 games
# (seed 30000) picking by win probability (bar: td4-85 / td5-20 at 45.5%).
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
QS="--set search.root_selection=q --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0"
OUT=runs/td6-checks.txt
for it in 0005 0010; do
  until run=$(ls -d runs/td6-2026* 2>/dev/null | head -1) && [ -n "$run" ] && cp=$run/checkpoints/iteration_$it.pt && [ -f $cp ] && [ $(( $(date +%s) - $(stat -c %Y $cp) )) -ge 60 ]; do sleep 60; done
  for obj in win spread; do
    echo "td6-$it $obj vs static seed7000 $(python evaluate.py --checkpoint $cp $QS --set search.q_objective=$obj --opponents quackle --games 1000 --seed 7000 --workers 8 --output runs/td6-checks.jsonl 2>> runs/td6-checks.err | grep ' win ')" >> $OUT
  done
  if [ $it = 0010 ]; then
    echo "td6-$it win vs quackle-sim 20s $(python evaluate.py --checkpoint $cp $QS --set search.q_objective=win --opponents quackle-sim --quackle-seconds 20 --games 500 --seed 30000 --workers 8 --output runs/td6-checks.jsonl 2>> runs/td6-checks.err | grep ' win ')" >> $OUT
  fi
done

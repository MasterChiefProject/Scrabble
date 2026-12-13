#!/usr/bin/env bash
# Once td5 iteration 20 (then 40) is saved: the tests that don't flatter endgame
# skill. (1) head-to-head vs td4 it85, both using td5's search settings (32
# candidates, endgame + pre-endgame search), 1000 games seed 9000; (2) vs Quackle's
# championship player, 500 games seed 30000 (td4-85 as trained: 45.5%; with td5's
# search: 45.6%).
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
T4=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
QS="--set search.root_selection=q --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0"
OUT=runs/td5-strong.txt
for it in 0020 0040; do
  run=$(ls -d runs/td5-2026* | head -1); cp=$run/checkpoints/iteration_$it.pt
  until [ -f $cp ] && [ $(( $(date +%s) - $(stat -c %Y $cp) )) -ge 60 ]; do sleep 60; done
  echo "td5-$it vs td4-85 (h2h)     $(python evaluate.py --checkpoint $cp $QS --opponents search --opponent-checkpoint $T4 --games 1000 --seed 9000 --workers 8 --output runs/td5-strong.jsonl 2>> runs/td5-strong.err | grep ' win ')" >> $OUT
  echo "td5-$it vs quackle-sim 20s  $(python evaluate.py --checkpoint $cp $QS --opponents quackle-sim --quackle-seconds 20 --games 500 --seed 30000 --workers 8 --output runs/td5-strong.jsonl 2>> runs/td5-strong.err | grep ' win ')" >> $OUT
done

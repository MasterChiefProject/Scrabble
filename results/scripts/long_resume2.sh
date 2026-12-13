#!/usr/bin/env bash
# Paused 2026-11-28 for the presentation evidence tests; resumes the long run (same
# settings, C++ movegen) automatically once they have all finished.
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
while pgrep -f "[p]eg2_paired.sh|[e]vidence_selfplay.sh|[e]vidence_championship.sh" > /dev/null; do sleep 120; done
(bash runs/watch_eval.sh "runs/long-2026*" runs/long-resume2-launch.out runs/long-quackle.txt 10 1000 7000 > runs/long-resume2-watch.out 2>&1 &)
python train.py --resume runs/long-20261127-223447 --set search.movegen=quackle --allow-config-change >> runs/long.log 2>&1
echo "train exit $?" | tee runs/long-resume2-launch.out

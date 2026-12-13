#!/usr/bin/env bash
# Resume the long run with the C++ move generator (search.movegen=quackle: exactly the
# same legal moves, 1.74x faster self-play in a paired test). Own watcher (skips
# iterations already in runs/long-quackle.txt).
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
(bash runs/watch_eval.sh "runs/long-2026*" runs/long-resume-launch.out runs/long-quackle.txt 10 1000 7000 > runs/long-resume-watch.out 2>&1 &)
python train.py --resume runs/long-20261127-223447 --set search.movegen=quackle --allow-config-change >> runs/long.log 2>&1
echo "train exit $?" | tee runs/long-resume-launch.out

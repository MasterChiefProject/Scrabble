#!/usr/bin/env bash
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
T=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
python scripts/midgame_diagnose.py --checkpoint $T --positions 1000 --samples 32 --workers 24 \
  --quackle-seconds 20 --output runs/midgame.jsonl > runs/midgame.out 2> runs/midgame.err

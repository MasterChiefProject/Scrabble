#!/usr/bin/env bash
# Style study on the warm start (imitation only, raw policy): did self-play change the style?
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
python scripts/midgame_diagnose.py --checkpoint runs/warm-pretrain-local/checkpoints/pretrained.pt --raw \
  --positions 1000 --samples 32 --workers 10 --quackle-seconds 20 --output runs/midgame-warm.jsonl \
  > runs/midgame-warm.out 2> runs/midgame-warm.err

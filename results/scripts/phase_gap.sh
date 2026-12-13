#!/usr/bin/env bash
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
T=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
python scripts/phase_gap.py --checkpoint $T --positions 600 --samples 24 --workers 6 \
  --quackle-seconds 20 --output runs/phase-gap.jsonl > runs/phase-gap.out 2> runs/phase-gap.err

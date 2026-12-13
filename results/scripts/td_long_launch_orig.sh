#!/usr/bin/env bash
# Long-training test (tdlong): is the TD plateau just "not trained long enough"?
# Continues td-q iteration 100 with td-q's fast settings (no luck sampling) for
# ITERS x GAMES self-play games (default 500 x 2000 = 1M) with a cosine learning-
# rate decay from 5e-4 to 5% of it over the whole run.
# The cosine span is iterations * steps_per_iteration; with samples_per_position 2
# each iteration trains ceil(2 * ~46k positions / 512) ~= 180 steps, so
# steps_per_iteration is set to that (it is otherwise unused when
# samples_per_position is set). Overrides for a smoke test: NAME ITERS GAMES
# WORKERS STEPS OUT_ROOT LOG CKPT.
set -u
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
NAME=${NAME:-tdlong}; ITERS=${ITERS:-500}; GAMES=${GAMES:-2000}; WORKERS=${WORKERS:-31}
STEPS=${STEPS:-180}; OUT_ROOT=${OUT_ROOT:-runs}; LOG=${LOG:-runs/tdlong.log}
INIT=$(ls -d runs/td-q-2026* | head -1)/checkpoints/iteration_0100.pt
python train.py --config configs/warm.yaml --set name=$NAME --set output_root=$OUT_ROOT \
  --set init_from=$INIT \
  --set iterations=$ITERS --set model.q_head=true \
  --set search.root_selection=q --set search.q_prior_weight=1.0 --set search.q_temperature=2.0 \
  --set search.root_noise_fraction=0 \
  --set selfplay.workers=$WORKERS --set selfplay.inference=server --set selfplay.inference_batch_size=64 \
  --set selfplay.games_per_iteration=$GAMES \
  --set selfplay.full_search_probability=1.0 --set selfplay.full_simulations=1 \
  --set selfplay.td_lambda=0.7 --set selfplay.explore_epsilon=0.1 \
  --set replay.capacity=500000 --set training.samples_per_position=2 \
  --set training.batch_size=512 --set training.learning_rate=0.0005 \
  --set training.lr_schedule=cosine --set training.lr_min_factor=0.05 \
  --set training.steps_per_iteration=$STEPS \
  --set training.value_target_q_weight=0 --set training.q_loss_weight=1.0 \
  --set evaluation.every=0 --set arena.mode=off --set checkpoint.every=${CKPT:-25} \
  > $LOG 2>&1
echo "train exit $?"

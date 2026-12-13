#!/usr/bin/env bash
# Run 3 (td3): td-q iteration 100 + afterstate head (TD-Gammon style board-after-move value) on the top 12 candidates.
# TD(lambda) move-value self-play from the Quackle warm start (TD-Gammon / DouZero style).
# The network gains a Q head (spread-to-go per candidate). Self-play plays
# argmax(log prior + 100 * Q / 2 points) with no search, so games are cheap
# (~2000 per iteration); Q learns from TD(lambda=0.7) targets.
set -u
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
python train.py --config configs/warm.yaml --set name=td3 \
  --set init_from=runs/td-q-20261126-095347/checkpoints/iteration_0100.pt \
  --set iterations=100 --set model.q_head=true --set model.after_head=true --set model.after_top=12 \
  --set search.root_selection=q --set search.q_prior_weight=1.0 --set search.q_temperature=2.0 \
  --set search.root_noise_fraction=0 \
  --set selfplay.workers=31 --set selfplay.inference=server --set selfplay.inference_batch_size=64 --set selfplay.games_per_iteration=2000 \
  --set selfplay.full_search_probability=1.0 --set selfplay.full_simulations=1 \
  --set selfplay.td_lambda=0.7 --set selfplay.explore_epsilon=0.1 \
  --set replay.capacity=500000 --set training.samples_per_position=2 \
  --set training.batch_size=512 --set training.learning_rate=0.0005 \
  --set training.value_target_q_weight=0 --set training.q_loss_weight=1.0 \
  --set evaluation.every=0 --set arena.mode=off --set checkpoint.every=5 \
  > runs/td3.log 2>&1
echo "train exit $?"

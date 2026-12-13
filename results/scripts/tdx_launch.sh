#!/usr/bin/env bash
# tdx: TD(lambda) self-play FROM SCRATCH (no Quackle warm start) with a small
# network (32 channels x 4 blocks), pure Q play (the policy head only distills
# it), 32 candidates, exact endgame playouts (bag empty: every candidate played
# out to the end by the Q agent after the opponent's worst-for-us of its 2 best
# replies), luck-adjusted TD(0.7) targets, epsilon 0.1, local CPU inference.
# Updated 2026-11-27 with the experiments (see scripts/delta/tdx.sbatch header):
# pre-endgame CRN dropped, 32 candidates, luck adjustment added.
# Cosine lr 1e-3 -> 5%; steps_per_iteration ~= 2 * positions per iteration / 512.
# Overrides for a smoke test: NAME ITERS GAMES WORKERS STEPS OUT_ROOT LOG CKPT.
set -u
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
NAME=${NAME:-tdx}; ITERS=${ITERS:-100}; GAMES=${GAMES:-3000}; WORKERS=${WORKERS:-31}
STEPS=${STEPS:-360}; OUT_ROOT=${OUT_ROOT:-runs}; LOG=${LOG:-runs/tdx.log}
python train.py --config configs/gpu.yaml --set name=$NAME --set output_root=$OUT_ROOT \
  --set iterations=$ITERS --set runtime.precision=bf16 \
  --set model.channels=32 --set model.blocks=4 --set model.latent=128 \
  --set model.rack_dim=32 --set model.belief_dim=32 --set model.move_dim=64 \
  --set model.policy_hidden=128 --set model.value_hidden=128 --set model.q_head=true \
  --set search.candidates=32 --set search.shortlist=mixed --set search.root_selection=q \
  --set search.q_prior_weight=0.0 --set search.q_temperature=2.0 --set search.root_noise_fraction=0 \
  --set search.endgame_playout=true --set search.endgame_replies=2 \
  --set search.crn_bag=0 \
  --set selfplay.workers=$WORKERS --set selfplay.inference=local \
  --set selfplay.games_per_iteration=$GAMES \
  --set selfplay.full_search_probability=1.0 --set selfplay.luck_samples=8 \
  --set selfplay.td_lambda=0.7 --set selfplay.explore_epsilon=0.1 \
  --set replay.capacity=500000 --set training.samples_per_position=2 \
  --set training.batch_size=512 --set training.learning_rate=0.001 \
  --set training.lr_schedule=cosine --set training.lr_min_factor=0.05 \
  --set training.steps_per_iteration=$STEPS \
  --set training.value_target_q_weight=0 --set training.q_loss_weight=1.0 \
  --set evaluation.every=0 --set arena.mode=off --set checkpoint.every=${CKPT:-5} \
  > $LOG 2>&1
echo "train exit $?"

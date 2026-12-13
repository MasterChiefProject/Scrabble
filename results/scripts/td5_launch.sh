#!/usr/bin/env bash
# td5: continue td4 iteration 85 (best network; luck-adjusted, calibrated Q) with
#   - a wider candidate list: 32 moves (mixed shortlist) instead of 16; Quackle's
#     move is in the 16-list 88.5% of the time (0.49 equity/move lost), in the
#     32-list 93.4% (0.23 lost)
#   - exact endgame search (bag empty): every candidate played out to the end by
#     the Q agent after the opponent's worst-for-us of its 2 best replies
#   - pre-endgame CRN lookahead (bag 1-6): 6 candidates x 4 shared worlds, 2 plies,
#     Q-agent replies, Q leaf
#   - otherwise td4's settings: prior + Q play, TD(0.7), luck-adjusted targets (8 draws),
#     epsilon 0.1; cosine lr 5e-4 -> 5% over the run.
# Overrides for a smoke test: NAME ITERS GAMES WORKERS STEPS OUT_ROOT LOG CKPT INFER CRN_BAG
# (CRN_BAG=0 turns the pre-endgame lookahead off).
set -u
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
NAME=${NAME:-td5}; ITERS=${ITERS:-40}; GAMES=${GAMES:-2000}; WORKERS=${WORKERS:-31}
CRN_BAG=${CRN_BAG:-6}; STEPS=${STEPS:-180}; OUT_ROOT=${OUT_ROOT:-runs}; LOG=${LOG:-runs/td5.log}; INFER=${INFER:-server}
INIT=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
python train.py --config configs/warm.yaml --set name=$NAME --set output_root=$OUT_ROOT \
  --set init_from=$INIT --set iterations=$ITERS --set model.q_head=true \
  --set search.candidates=32 --set search.root_selection=q \
  --set search.q_prior_weight=1.0 --set search.q_temperature=2.0 --set search.root_noise_fraction=0 \
  --set search.endgame_playout=true --set search.endgame_replies=2 \
  --set search.crn_bag=$CRN_BAG --set search.crn_reply=q --set search.crn_leaf=q \
  --set search.crn_candidates=6 --set search.crn_plies=2 --set search.simulations=24 \
  --set selfplay.workers=$WORKERS --set selfplay.inference=$INFER --set selfplay.inference_batch_size=64 \
  --set selfplay.luck_samples=8 --set selfplay.games_per_iteration=$GAMES \
  --set selfplay.full_search_probability=1.0 --set selfplay.full_simulations=24 \
  --set selfplay.td_lambda=0.7 --set selfplay.explore_epsilon=0.1 \
  --set replay.capacity=500000 --set training.samples_per_position=2 \
  --set training.batch_size=512 --set training.learning_rate=0.0005 \
  --set training.lr_schedule=cosine --set training.lr_min_factor=0.05 \
  --set training.steps_per_iteration=$STEPS \
  --set training.value_target_q_weight=0 --set training.q_loss_weight=1.0 \
  --set evaluation.every=0 --set arena.mode=off --set checkpoint.every=${CKPT:-5} \
  > $LOG 2>&1
echo "train exit $?"

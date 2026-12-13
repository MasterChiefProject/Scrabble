#!/usr/bin/env bash
# td6: continue a td5 checkpoint (INIT) with a WIN HEAD (per-candidate P(win), TD(lambda)
# on game results; evaluate with --set search.q_objective=win as well as spread).
#
# MODE=q (default): td5's self-play (1-ply Q agent, exact endgame, 2-ply pre-endgame
#   lookahead, luck-adjusted targets, batched GPU inference).
# MODE=shrink: expert-iteration style. 15% of moves get the shrinkage lookahead
#   (6 candidates x 16 shared worlds, 2 plies, tau 5, leaves in points) and become
#   policy targets; the rest play the network's own choice (1-sample searches skip
#   rollouts). No luck sampling (searched moves bootstrap from the network's Q),
#   per-worker CPU inference (sequential rollouts; 2.7x faster than batching).
# Mode-specific settings come LAST so they override the shared ones.
# Overrides: INIT NAME ITERS GAMES WORKERS STEPS OUT_ROOT LOG CKPT MODE.
set -u
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
NAME=${NAME:-td6}; ITERS=${ITERS:-30}; GAMES=${GAMES:-2000}; WORKERS=${WORKERS:-31}
STEPS=${STEPS:-180}; OUT_ROOT=${OUT_ROOT:-runs}; LOG=${LOG:-runs/td6.log}
INIT=${INIT:?set INIT to the checkpoint to continue}
if [ "${MODE:-q}" = shrink ]; then
  TAIL="--set search.root_selection=crn --set search.crn_leaf=qraw --set search.crn_shrink_tau=5
        --set search.crn_candidates=6 --set search.crn_plies=2 --set search.simulations=96
        --set selfplay.full_search_probability=0.15 --set selfplay.full_simulations=96
        --set selfplay.fast_simulations=6 --set selfplay.luck_samples=0 --set selfplay.inference=local"
else
  TAIL="--set search.root_selection=q --set search.crn_bag=6 --set search.crn_leaf=q
        --set search.crn_candidates=6 --set search.crn_plies=2 --set search.simulations=24
        --set selfplay.full_search_probability=1.0 --set selfplay.full_simulations=24
        --set selfplay.luck_samples=8 --set selfplay.inference=server --set selfplay.inference_batch_size=64"
fi
python train.py --config configs/warm.yaml --set name=$NAME --set output_root=$OUT_ROOT \
  --set init_from=$INIT --set iterations=$ITERS --set model.q_head=true --set model.win_head=true \
  --set search.candidates=32 --set search.q_objective=spread --set search.crn_reply=q \
  --set search.q_prior_weight=1.0 --set search.q_temperature=2.0 --set search.root_noise_fraction=0 \
  --set search.endgame_playout=true --set search.endgame_replies=2 \
  --set selfplay.workers=$WORKERS --set selfplay.games_per_iteration=$GAMES \
  --set selfplay.td_lambda=0.7 --set selfplay.explore_epsilon=0.1 \
  --set replay.capacity=500000 --set training.samples_per_position=2 \
  --set training.batch_size=512 --set training.learning_rate=0.0005 \
  --set training.lr_schedule=cosine --set training.lr_min_factor=0.05 \
  --set training.steps_per_iteration=$STEPS \
  --set training.value_target_q_weight=0 --set training.q_loss_weight=1.0 --set training.win_loss_weight=1.0 \
  --set evaluation.every=0 --set arena.mode=off --set checkpoint.every=${CKPT:-5} \
  $TAIL > $LOG 2>&1
echo "train exit $?"

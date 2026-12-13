#!/usr/bin/env bash
# CRN search diagnostics with the warm start vs Quackle (200 games, seed 5000).
set -u
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
W=${W:-11}
PRE=runs/warm-pretrain-local/checkpoints/pretrained.pt
for spec in "$@"; do   # spec = sims:candidates:leaf
  IFS=: read sims k leaf plies <<< "$spec"; plies=${plies:-2}
  echo "=== crn sims=$sims k=$k leaf=$leaf plies=$plies $(date +%T)"
  python evaluate.py --checkpoint $PRE --set search.root_selection=crn --set search.simulations=$sims \
    --set search.crn_candidates=$k --set search.crn_leaf=$leaf --set search.crn_plies=$plies --opponents quackle --games 200 \
    --seed 5000 --workers $W --output runs/crn-diag.jsonl 2>&1 | grep "vs quackle  " | sed "s/^/crn-$sims-$k-$leaf-p$plies /"
done

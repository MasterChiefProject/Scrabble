#!/usr/bin/env bash
# After the value-data run finishes: raw policy, CRN (margin/value leaf, 48/192) and PUCT vs Quackle.
set -u
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
RUN=$(ls -d runs/valuedata-2026* | head -1)
[ -f "$RUN/checkpoints/iteration_0030.pt" ] || { echo "no final checkpoint"; exit 1; }
CP=$RUN/checkpoints/iteration_0030.pt
ev() { tag="$1"; shift; python evaluate.py --checkpoint $CP "$@" --set search.root_noise_fraction=0 --opponents quackle --games 200 --seed 5000 --workers 31 --output runs/valuedata-quackle.jsonl 2>&1 | grep "vs quackle  " | sed "s/^/$tag /"; }
ev raw-sims1       --set search.simulations=1 --set search.root_selection=puct
ev crn48-margin    --set search.root_selection=crn --set search.simulations=48 --set search.crn_candidates=6 --set search.crn_leaf=margin
ev crn48-value     --set search.root_selection=crn --set search.simulations=48 --set search.crn_candidates=6 --set search.crn_leaf=value
ev puct32          --set search.simulations=32 --set search.root_selection=puct
ev crn192-margin   --set search.root_selection=crn --set search.simulations=192 --set search.crn_candidates=6 --set search.crn_leaf=margin
echo DONE

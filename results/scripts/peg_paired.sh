#!/usr/bin/env bash
# Paired A/B of the 1-tile pre-endgame solver vs Quackle STATIC (deterministic, as is
# our agent): the same 2000 deals with and without search.peg_one; games are identical
# until the first one-tile-in-bag decision, so the difference is the solver's effect.
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
T=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
S="--set search.root_selection=q --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0 --set search.endgame_playout=true --set search.endgame_replies=2 --set search.movegen=quackle"
for arm in off on; do
  P=""; [ $arm = on ] && P="--set search.peg_one=true --set search.peg_candidates=10 --set search.peg_replies=4"
  echo "td4-it85 endgame + peg $arm vs static seed40000 $(python evaluate.py --checkpoint $T $S $P --worker-device cuda --opponents quackle --games 2000 --seed 40000 --workers 16 --output runs/peg-paired-$arm.jsonl 2>> runs/vs-sim.err | grep ' win ')" >> runs/vs-sim.txt
done

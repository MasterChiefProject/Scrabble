#!/usr/bin/env bash
# Evidence 2b: same 4000 fresh deals (seed 60000) vs Quackle static, every network given
# the long run's search settings (32 candidates, exact endgame, 2-ply pre-endgame
# lookahead), so td4 it85 vs the long run compares the networks alone (warm has no Q head, so it cannot use these searches).
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
OUT=runs/evidence.txt
W=runs/warm-pretrain-local/checkpoints/pretrained.pt
T4=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
SRCH="--set search.candidates=32 --set search.endgame_playout=true --set search.endgame_replies=2 --set search.crn_bag=6 --set search.crn_reply=q --set search.crn_leaf=q --set search.crn_candidates=6 --set search.crn_plies=2 --set search.simulations=24 --set search.movegen=quackle --set search.root_noise_fraction=0"
ev() { python evaluate.py "$@" $SRCH --opponents quackle --games 4000 --seed 60000 --workers 8 --worker-device cuda --output runs/evidence.jsonl 2>> runs/evidence.err | grep ' win '; }
echo "=== Evidence 2b: same deals, all with the long run's search settings" >> $OUT
echo "td4 it85 + long's search     $(ev --checkpoint $T4 --set search.root_selection=q --set search.q_prior_weight=1.0)" >> $OUT

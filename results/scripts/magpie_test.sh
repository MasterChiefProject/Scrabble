#!/usr/bin/env bash
# Our Evidence-1 agent vs MAGPIE (C successor of Macondo): sim (10 s, 1 thread) with bag > 4,
# pre-endgame solver with bag 1-4, endgame solver with bag 0. WOW24 KWG, NWL23 leaves/strategy.
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
while pgrep -f "bash runs/macondo_test.sh" >/dev/null || pgrep -f "bash runs/champ_leave.sh" >/dev/null; do sleep 30; done
T=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
S="--set search.root_selection=q --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0 --set search.endgame_playout=true --set search.endgame_replies=2 --set search.movegen=quackle --set search.peg_one=true --set search.peg_candidates=10 --set search.peg_replies=4 --set search.peg_max_bag=1"
echo "td4-it85 endgame + peg vs MAGPIE 10s seed50000 $(MAGPIE_SECONDS=10 python evaluate.py --checkpoint $T $S --worker-device cuda --opponents magpie --games 1000 --seed 50000 --workers 24 --output runs/magpie.jsonl 2>> runs/magpie.err | grep ' win ')" >> runs/vs-sim.txt

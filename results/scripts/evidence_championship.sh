#!/usr/bin/env bash
# Evidence 1: the definitive test vs Quackle's championship player (Smart Bogowin,
# 20 s/turn) on 4000 FRESH deals (seed 50000, never used): td4 it85 (self-play network)
# + exact endgame + exact pre-endgame solving. Pre-endgame depth chosen by the earlier
# 1000-game championship results: 2 tiles if it scored >= the 1-tile version (48.7%).
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
while pgrep -f "[p]eg2_paired.sh" > /dev/null; do sleep 60; done
OUT=runs/evidence.txt
peg2=$(grep "peg 2-tile vs quackle-sim" runs/vs-sim.txt | tail -1 | grep -o 'win [0-9.]*' | awk '{print $2}')
BAG=1; if [ -n "$peg2" ] && awk "BEGIN{exit !($peg2 >= 0.487)}"; then BAG=2; fi
T4=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
S="--set search.root_selection=q --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0 --set search.endgame_playout=true --set search.endgame_replies=2 --set search.movegen=quackle --set search.peg_one=true --set search.peg_candidates=10 --set search.peg_replies=4 --set search.peg_max_bag=$BAG"
echo "=== Evidence 1: fresh deals seed 50000, 4000 games vs Quackle championship (20 s/turn); pre-endgame up to $BAG tile(s) (2-tile 1000-game result: ${peg2:-none}) ($(date -u +%F))" >> $OUT
echo "td4 it85 + exact endgame + pre-endgame  $(python evaluate.py --checkpoint $T4 $S --worker-device cuda --opponents quackle-sim --quackle-seconds 20 --games 4000 --seed 50000 --workers 20 --output runs/evidence.jsonl 2>> runs/evidence.err | grep ' win ')" >> $OUT

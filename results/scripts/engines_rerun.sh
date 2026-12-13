#!/usr/bin/env bash
# Rerun of the Macondo-sim and MAGPIE matches after the 05:13 crash: both engines reserved
# 12-23 GB of RAM per process for endgame transposition tables (now capped at 0.5% of RAM),
# and the warm self-play run started at 04:59 was using ~44 GB. 10 workers to share the machine.
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
T=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
S="--set search.root_selection=q --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0 --set search.endgame_playout=true --set search.endgame_replies=2 --set search.movegen=quackle --set search.peg_one=true --set search.peg_candidates=10 --set search.peg_replies=4 --set search.peg_max_bag=1"
echo "td4-it85 endgame + peg vs MACONDO-SIM seed50000 $(python evaluate.py --checkpoint $T $S --worker-device cuda --opponents macondo-sim --games 1000 --seed 50000 --workers 10 --output runs/macondo-sim.jsonl 2>> runs/macondo-sim.err | grep ' win ')" >> runs/vs-sim.txt
echo "td4-it85 endgame + peg vs MAGPIE 10s seed50000 $(MAGPIE_SECONDS=10 python evaluate.py --checkpoint $T $S --worker-device cuda --opponents magpie --games 1000 --seed 50000 --workers 10 --output runs/magpie.jsonl 2>> runs/magpie2.err | grep ' win ')" >> runs/vs-sim.txt

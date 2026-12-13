#!/usr/bin/env bash
# td4 it85 vs Quackle's championship player (Smart Bogowin, 20 s/turn tournament
# setting), 500 games each, seed 30000: as trained (16 candidates, no search) and
# with the exact endgame + pre-endgame search (E's best setup vs static Quackle).
# (An earlier run, runs/vs-sim-INVALID-bridge-bug.txt, fed Quackle a corrupted bag.)
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
T=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
Q="--set search.root_selection=q --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0"
LATE="--set search.endgame_playout=true --set search.endgame_replies=2 --set search.crn_bag=6 --set search.crn_reply=q --set search.crn_leaf=q --set search.crn_candidates=6 --set search.crn_plies=2 --set search.simulations=24"
ev() { python evaluate.py --checkpoint $T $Q "$@" --opponents quackle-sim --quackle-seconds 20 --games 500 \
         --seed 30000 --workers 8 --output runs/vs-sim.jsonl 2>> runs/vs-sim.err | grep ' win '; }
echo "td4-it85 no search       vs quackle-sim 20s $(ev)" >> runs/vs-sim.txt
echo "td4-it85 + late search   vs quackle-sim 20s $(ev $LATE)" >> runs/vs-sim.txt

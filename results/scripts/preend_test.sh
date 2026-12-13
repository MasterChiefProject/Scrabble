#!/usr/bin/env bash
# Eval-only test of a stronger pre-endgame search on td4 it85 vs Quackle's
# championship player (500 games seed 30000; bar: 45.5% no search, 45.6% with
# endgame + 2-ply pre-endgame lookahead). Pre-endgame (bag 1-6): top 8 candidates by Q,
# each simulated TO THE END of the game (crn_plies 40, Q-agent replies) on 12
# shared sampled worlds; terminal leaves score win/loss, so it picks by win rate.
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
T=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
Q="--set search.root_selection=q --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0"
PRE="--set search.endgame_playout=true --set search.endgame_replies=2 --set search.crn_bag=6 --set search.crn_reply=q --set search.crn_leaf=q --set search.crn_candidates=8 --set search.crn_plies=40 --set search.simulations=96"
echo "td4-it85 + endgame + preendgame-to-end  vs quackle-sim 20s $(python evaluate.py --checkpoint $T $Q $PRE --opponents quackle-sim --quackle-seconds 20 --games 500 --seed 30000 --workers 8 --output runs/vs-sim.jsonl 2>> runs/vs-sim.err | grep ' win ')" >> runs/vs-sim.txt

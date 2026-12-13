#!/usr/bin/env bash
# Alpha-beta endgame solver (C++, width 12, depth 6, 20k nodes) replacing the Q-agent playouts at
# bag 0 and inside the exact 1-tile pre-endgame. Same 1000 championship games as before
# (seed 30000): endgame playouts only 46.6%, + 1-tile peg 48.7%. Then 4000 fresh (seed 50000: 46.1%).
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
T=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
S="--set search.root_selection=q --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0 --set search.endgame_playout=true --set search.endgame_replies=2 --set search.movegen=quackle --set search.peg_one=true --set search.peg_candidates=10 --set search.peg_replies=4 --set search.peg_max_bag=1 --set search.endgame_solver=true ${EXTRA:-}"
echo "td4-it85 SOLVER endgame + 1-tile peg vs static seed40000 $(python evaluate.py --checkpoint $T $S --worker-device cuda --opponents quackle --games 2000 --seed 40000 --workers ${WORKERS:-16} --output runs/solver.jsonl 2>> runs/solver.err | grep ' win ')" >> runs/vs-sim.txt
echo "td4-it85 SOLVER endgame + 1-tile peg vs quackle-sim 20s seed30000 $(python evaluate.py --checkpoint $T $S --worker-device cuda --opponents quackle-sim --quackle-seconds 20 --games 1000 --seed 30000 --workers ${WORKERS:-16} --output runs/solver.jsonl 2>> runs/solver.err | grep ' win ')" >> runs/vs-sim.txt

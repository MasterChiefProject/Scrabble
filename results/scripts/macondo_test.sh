#!/usr/bin/env bash
# Our Evidence-1 agent (td4-85 + endgame + exact 1-tile pre-endgame) vs Macondo, WOW24 KWG built by
# scripts/kwg_build.py, NWL23 leaves. Static bot 2000 games, then simming bot 1000 games.
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
while pgrep -f "bash runs/champ_leave.sh" >/dev/null; do sleep 30; done
T=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
S="--set search.root_selection=q --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0 --set search.endgame_playout=true --set search.endgame_replies=2 --set search.movegen=quackle --set search.peg_one=true --set search.peg_candidates=10 --set search.peg_replies=4 --set search.peg_max_bag=1"
echo "td4-it85 endgame + peg vs MACONDO static seed50000 $(python evaluate.py --checkpoint $T $S --worker-device cuda --opponents macondo --games 2000 --seed 50000 --workers 24 --output runs/macondo.jsonl 2>> runs/macondo.err | grep ' win ')" >> runs/vs-sim.txt
echo "td4-it85 endgame + peg vs MACONDO-SIM seed50000 $(python evaluate.py --checkpoint $T $S --worker-device cuda --opponents macondo-sim --games 1000 --seed 50000 --workers 24 --output runs/macondo.jsonl 2>> runs/macondo.err | grep ' win ')" >> runs/vs-sim.txt

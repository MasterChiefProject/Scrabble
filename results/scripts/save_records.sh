#!/usr/bin/env bash
# Copies run records from runs/ (git-ignored) into results/ for committing: per-run configs and
# training metrics, evaluation game records, compressed logs, result summaries, run scripts,
# and the checkpoints the evidence relies on.
cd ~/RackZero
mkdir -p results/runs results/games results/logs results/scripts results/checkpoints
for d in runs/*/; do
  n=$(basename "$d"); mkdir -p "results/runs/$n"
  for f in config.yaml environment.json metrics.csv metrics.jsonl pretrain.jsonl benchmark.jsonl; do
    [ -f "$d$f" ] && cp "$d$f" "results/runs/$n/"
  done
done
cp runs/*.jsonl results/games/
for f in runs/*.log runs/*.err runs/*.out; do [ -s "$f" ] && gzip -c "$f" > "results/logs/$(basename "$f").gz"; done
cp runs/*.txt results/
cp runs/*.sh results/scripts/
cp runs/td4-2026*/checkpoints/iteration_0085.pt results/checkpoints/td4-iteration_0085.pt
cp runs/warm-pretrain-local/checkpoints/pretrained.pt results/checkpoints/warm-pretrained.pt
cp runs/long-2026*/checkpoints/iteration_0020.pt results/checkpoints/long-iteration_0020.pt

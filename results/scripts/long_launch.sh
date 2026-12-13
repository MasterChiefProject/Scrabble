#!/usr/bin/env bash
# "long": the train-longer test with a properly decaying learning rate. Continues td6
# it10 (win head kept, moves chosen by points) with td5's settings (MODE=q of
# td6_launch.sh: 32 candidates, exact endgame, 2-ply pre-endgame lookahead,
# luck-adjusted TD targets) for 150 iterations x 2000 games, cosine lr 5e-4 -> 2.5e-5.
# Starts after runs/shrink_confirm.sh finishes. Watcher: static Quackle every 10 iters.
cd ~/RackZero
while pgrep -f "[s]hrink_confirm.sh" > /dev/null; do sleep 60; done
INIT=$(ls -d runs/td6-2026* | head -1)/checkpoints/iteration_0010.pt
(bash runs/watch_eval.sh "runs/long-2026*" runs/long-launch.out runs/long-quackle.txt 10 1000 7000 > runs/long-watch.out 2>&1 &)
INIT=$INIT MODE=q NAME=long ITERS=150 CKPT=10 LOG=runs/long.log bash runs/td6_launch.sh | tee runs/long-launch.out

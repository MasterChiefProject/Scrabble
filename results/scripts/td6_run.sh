#!/usr/bin/env bash
# td6 = td5 setup + win head, 10 iterations from td5 it20 (MODE=q).
cd ~/RackZero
INIT=runs/td5-20261127-094012/checkpoints/iteration_0020.pt MODE=q ITERS=10 bash runs/td6_launch.sh | tee runs/td6-launch.out

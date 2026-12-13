#!/usr/bin/env bash
# Runs after td4 finishes, in order (results in runs/checks.txt):
#   A. 1000-game td4 confirmation vs Quackle (seed 7000, same games as td-confirm.txt)
#   B. head-to-head vs earlier selves (1000 games, seed 9000): is it learning at all?
#   C. ground-truth move quality (scripts/move_quality.py), two rollout yardsticks
#   D. lookahead with Q: CRN search scored by the Q head vs Quackle (seed 7000)
#   E. the long-training test (tdlong) with its watcher
set -u
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
log() { echo "$(date '+%F %T') $*"; }
CHK=runs/checks.txt
log "waiting for td4"
until grep -q "train exit" runs/td4-launch.out 2>/dev/null; do sleep 60; done
log "td4 finished: $(cat runs/td4-launch.out)"
while pgrep -f "watch_eval.sh runs/td4-202[6]" > /dev/null; do sleep 30; done

W=runs/warm-pretrain-local/checkpoints/pretrained.pt
Q=$(ls -d runs/td-q-2026* | head -1)/checkpoints
T=$(ls -d runs/td4-2026* | head -1)/checkpoints
QS="--set search.root_selection=q --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0"
q() { python evaluate.py "$@" --opponents quackle --games ${GAMES:-1000} --seed 7000 --workers 24 \
        --output runs/checks.jsonl 2>&1 | grep "vs quackle  "; }
h2h() { python evaluate.py "$@" --games 1000 --seed 9000 --workers 24 \
          --output runs/checks.jsonl 2>&1 | grep "vs search  "; }
RAW="--opponents search --opponent-checkpoint $W --opponent-set root_selection=puct --opponent-set simulations=1"

echo "=== A. td4 (stopped at it85) vs Quackle, 1000 games seed 7000 (td-q it100: 0.529/+5.6, pure Q 0.534/+4.9; warm raw 0.502/-0.6)" >> $CHK
for it in 0020 0085; do
  echo "td4-it$it prior+Q  $(q --checkpoint $T/iteration_$it.pt $QS)" >> $CHK
  echo "td4-it$it pureQ    $(q --checkpoint $T/iteration_$it.pt $QS --set search.q_prior_weight=0.0)" >> $CHK
done
log "A done"

echo "=== B. head-to-head, 1000 games seed 9000 (first agent's win rate / margin)" >> $CHK
echo "tdq100 vs warm-raw     $(h2h --checkpoint $Q/iteration_0100.pt $QS $RAW)" >> $CHK
echo "tdq100-pureQ vs warm-raw $(h2h --checkpoint $Q/iteration_0100.pt $QS --set search.q_prior_weight=0.0 $RAW)" >> $CHK
echo "tdq100 vs tdq30        $(h2h --checkpoint $Q/iteration_0100.pt $QS --opponents search --opponent-checkpoint $Q/iteration_0030.pt)" >> $CHK
echo "td4-85 vs warm-raw    $(h2h --checkpoint $T/iteration_0085.pt $QS $RAW)" >> $CHK
echo "td4-85 vs tdq100      $(h2h --checkpoint $T/iteration_0085.pt $QS --opponents search --opponent-checkpoint $Q/iteration_0100.pt)" >> $CHK
echo "td4-85 vs td4-20      $(h2h --checkpoint $T/iteration_0085.pt $QS --opponents search --opponent-checkpoint $T/iteration_0020.pt)" >> $CHK
log "B done"

AGENTS="--agent warm=$W:raw --agent tdq30=$Q/iteration_0030.pt:q1 --agent tdq100=$Q/iteration_0100.pt:q1
  --agent tdq100q=$Q/iteration_0100.pt:q0 --agent td4_20=$T/iteration_0020.pt:q1
  --agent td4_85=$T/iteration_0085.pt:q1 --agent td4_85q=$T/iteration_0085.pt:q0"
for yard in warm tdq100; do
  R=$W; [ $yard = tdq100 ] && R=$Q/iteration_0100.pt
  echo "=== C. move quality, rollouts by $yard (3000 positions from tdq100 self-play, 32 samples)" >> $CHK
  python scripts/move_quality.py $AGENTS --reference tdq100 --baseline warm --rollout $R \
    --positions 3000 --samples 32 --workers 31 --seed 11000 \
    --output runs/move-quality-$yard.jsonl > runs/move-quality-$yard.out 2>&1
  sed -n '/^move quality over/,$p' runs/move-quality-$yard.out >> $CHK
  log "C ($yard) done"
done

echo "=== D. lookahead with Q: tdq100 CRN search, Q leaf, 2 plies, 6 candidates, vs Quackle seed 7000 (no search: 0.529/+5.6)" >> $CHK
CRN="--set search.root_selection=crn --set search.crn_leaf=q --set search.crn_plies=2 --set search.crn_candidates=6 --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0"
for sims in 48 96; do
  echo "crn-q $sims sims (600 games) $(GAMES=600 q --checkpoint $Q/iteration_0100.pt $CRN --set search.simulations=$sims)" >> $CHK
done
log "D done"

free_gb=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
if [ "$free_gb" -lt 3 ]; then
  log "ABORT: only ${free_gb} GB free on /; tdlong not launched"
  exit 1
fi
log "launching tdlong (${free_gb} GB free)"
(bash runs/watch_eval.sh "runs/tdlong-2026*" runs/tdlong-launch.out runs/tdlong-quackle.txt 25 1000 7000 > runs/tdlong-watch.out 2>&1 &)
bash runs/td_long_launch.sh > runs/tdlong-launch.out 2>&1
log "tdlong finished: $(cat runs/tdlong-launch.out)"

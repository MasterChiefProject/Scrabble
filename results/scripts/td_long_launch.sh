#!/usr/bin/env bash
# Called at the end of runs/td_long_chain.sh (its stdout -> runs/tdlong-launch.out).
# 2026-11-27, at the user's request: instead of tdlong (runs/td_long_launch_orig.sh)
# and tdx (runs/tdx_launch.sh, not run), this runs
#   E. evaluation-only: td4 it85 vs Quackle with the wider list and the late-game
#      search, no extra training (1000 games seed 7000; baseline +8.6 in A)
#   F. td5 (runs/td5_launch.sh) with a watcher every 5 iterations (1000 games).
cd ~/RackZero
source ~/miniforge3/etc/profile.d/conda.sh && conda activate ~/rackzero-env
CHK=runs/checks.txt
T=$(ls -d runs/td4-2026* | head -1)/checkpoints/iteration_0085.pt
Q="--set search.root_selection=q --set search.q_prior_weight=1.0 --set search.root_noise_fraction=0"
LATE="--set search.endgame_playout=true --set search.endgame_replies=2 --set search.crn_bag=6 --set search.crn_reply=q --set search.crn_leaf=q --set search.crn_candidates=6 --set search.crn_plies=2 --set search.simulations=24"
q() { python evaluate.py --checkpoint $T $Q "$@" --opponents quackle --games 1000 --seed 7000 \
        --workers 24 --output runs/checks.jsonl 2>&1 | grep "vs quackle  "; }
echo "=== E. td4-it85 with no extra training, vs Quackle 1000 games seed 7000 (16 candidates, no search: +8.6)" >> $CHK
echo "32 candidates               $(q --set search.candidates=32)" >> $CHK
END="--set search.endgame_playout=true --set search.endgame_replies=2"
margin() { grep -o 'margin [-+0-9.]*' | awk '{print $2}'; }
both=$(q --set search.candidates=32 $LATE); echo "32 candidates + late search $both" >> $CHK
endonly=$(q --set search.candidates=32 $END); echo "32 candidates + endgame only $endonly" >> $CHK
echo "16 candidates + late search $(q $LATE)" >> $CHK
echo "$(date '+%F %T') E done"
# D showed the CRN lookahead can hurt (noisy comparisons): keep the pre-endgame
# lookahead in td5 only if it did at least as well as the endgame search alone.
mb=$(echo "$both" | margin); me=$(echo "$endonly" | margin)
if [ -n "$mb" ] && [ -n "$me" ] && awk "BEGIN{exit !($mb >= $me)}"; then CRN=6; else CRN=0; fi
echo "td5: pre-endgame lookahead crn_bag=$CRN (late search $mb vs endgame only $me)" >> $CHK
echo "$(date '+%F %T') td5 crn_bag=$CRN"
(bash runs/watch_eval.sh "runs/td5-2026*" runs/td5-launch.out runs/td5-quackle.txt 5 1000 7000 > runs/td5-watch.out 2>&1 &)
CRN_BAG=$CRN bash runs/td5_launch.sh | tee runs/td5-launch.out

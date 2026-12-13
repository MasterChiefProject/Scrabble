#!/usr/bin/env bash
# Waits for the engine rerun (pid 3457080), saves all records into results/, commits and pushes.
cd ~/RackZero
while kill -0 3457080 2>/dev/null; do sleep 60; done
bash runs/save_records.sh
cp /tmp/claude-131655089/-home-dnguyen2-RackZero/4b042aa7-d393-4f05-82d7-e61861f3d65e/scratchpad/rackzero-report.html results/report.html 2>/dev/null
git add results
git commit -q -m "Results: Macondo simming bot and MAGPIE matches

$(grep -E 'MACONDO-SIM|MAGPIE' runs/vs-sim.txt | tail -2)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
for i in $(seq 1 300); do timeout 120 git push origin tdx && { echo PUSHED; exit 0; }; sleep 600; done

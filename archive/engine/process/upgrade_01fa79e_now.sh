#!/bin/bash
# adopt template 0f8332d..01fa79e (batched) at the next restart window; resolve E-0027 / E-0034 escalations; T14 low priority
cd /login2-data/leesangjun/SJ/actquant/rloop
P=$(python3 -c "import json;print(json.load(open('process/engine.json'))['pid'])")
kill $P; while kill -0 $P 2>/dev/null; do sleep 2; done
rm -rf /tmp/claude-9112/-home1-leesangjun/5679ecf1-2e12-4871-9c24-0cd669ede693/scratchpad/bak_engine12; cp -r rloop /tmp/claude-9112/-home1-leesangjun/5679ecf1-2e12-4871-9c24-0cd669ede693/scratchpad/bak_engine12
if bash /tmp/claude-9112/-home1-leesangjun/5679ecf1-2e12-4871-9c24-0cd669ede693/scratchpad/stage19/rloop/host/install_engine.sh /tmp/claude-9112/-home1-leesangjun/5679ecf1-2e12-4871-9c24-0cd669ede693/scratchpad/stage19/rloop /login2-data/leesangjun/SJ/actquant/rloop; then echo 01fa79e > process/template_commit; else echo INSTALL FAILED; fi
python3 -m rloop thread priority T14 low
python3 -m rloop resolve --thread main "E-0027 BLOCKING escalation: accepted as failed, no rerun (directives 2026-12-04 15:05). E-0034 BLOCKING escalation: pre-audit size check was a false positive (Size 520 = seed evaluations inside one trajectory); one zero-GPU re-audit of the existing outputs with the deviation stated is approved (directives 2026-12-04 14:00)."
nohup python3 -u -m rloop cycle --max-iters 100000 > process/run_cycle_$(date +%m%d%H%M).log 2>&1 &
echo "- $(date '+%Y-%m-%d %H:%M'): template 0f8332d..01fa79e (4 commits) adopted (stage19, 114 tests pass; local slurm/job_prefix/measure patches kept), E-0027/E-0034 escalations resolved, T14 low, engine restarted." >> process/CHANGELOG.md
sleep 90; tail -14 $(ls -t process/run_cycle_*.log | head -1)

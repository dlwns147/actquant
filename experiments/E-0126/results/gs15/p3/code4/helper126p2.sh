#!/bin/bash
# E-0126 p2 Slurm helper (login node, nohup): waits until the listed Slurm jobs left the queue AND have an end line in jobs.jsonl (14 h max),
# copies /data-store1/.../E-0126/p2 (no .pt) -> results/p2/slurm, writes results/p2/summary_slurm.md (sum126.py), appends it to report.md.
# usage: bash helper126p2.sh <run_id:slurm_id> ...  |  --test <run_id:slurm_id>
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0126; A=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0126; J=$X/jobs.jsonl
done1() { local rid=${1%%:*} sid=${1##*:}; [ -z "$(squeue -h -j $sid 2>/dev/null)" ] && grep -q "\"run_id\": \"$rid\", \"event\": \"end\"" $J; }
if [ "$1" = --test ]; then shift; for p in "$@"; do done1 $p && echo "$p done" || echo "$p not done"; done; exit 0; fi
t0=$(date +%s)
while :; do left=0; for p in "$@"; do done1 $p || left=$((left + 1)); done; [ $left = 0 ] && break
  [ $(( $(date +%s) - t0 )) -gt 50400 ] && { echo "timeout, $left left"; break; }; sleep 120; done
mkdir -p $X/results/p2/slurm; rsync -a --exclude '*.pt' $A/p2/ $X/results/p2/slurm/
{ echo "## $(date -Is) helper126p2: $*"; python3 $X/code/sum126.py $X/results/p2/slurm; } > $X/results/p2/summary_slurm.md 2>&1
{ echo; echo "### helper 집계 p2 Slurm (자동, $(date '+%m-%d %H:%M'); 해석 없음, 표만)"; cat $X/results/p2/summary_slurm.md; } >> $X/report.md
echo "{\"run_id\": \"E-0126-p2-helper\", \"event\": \"end\", \"status\": \"done\", \"end\": $(date +%s), \"note\": \"results/p2/summary_slurm.md, appended to report.md\"}" >> $J

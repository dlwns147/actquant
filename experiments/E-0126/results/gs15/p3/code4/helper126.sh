#!/bin/bash
# E-0126 p1 helper (login node, nohup): waits until every listed Slurm job has left the queue AND has an end line in jobs.jsonl (or 14 h pass),
# then copies the outputs (/data-store1/.../E-0126/{p1,p1h,bench126*.json}, no .pt) to results/p1, writes results/p1/summary.md (sum126.py)
# and appends it to report.md under "### helper 집계". usage: bash helper126.sh <run_id:slurm_id> ...   |  bash helper126.sh --test <run_id:slurm_id>
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0126; A=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0126; J=$X/jobs.jsonl
done1() { local rid=${1%%:*} sid=${1##*:}; [ -z "$(squeue -h -j $sid 2>/dev/null)" ] && grep -q "\"run_id\": \"$rid\", \"event\": \"end\"" $J; }
if [ "$1" = --test ]; then shift; for p in "$@"; do done1 $p && echo "$p done" || echo "$p not done"; done; exit 0; fi
t0=$(date +%s)
while :; do
  left=0; for p in "$@"; do done1 $p || left=$((left + 1)); done
  [ $left = 0 ] && break
  [ $(( $(date +%s) - t0 )) -gt 50400 ] && { echo "timeout, $left left"; break; }
  sleep 120
done
mkdir -p $X/results/p1
rsync -a --exclude '*.pt' $A/p1 $A/p1h $X/results/p1/ 2>/dev/null; cp $A/bench126*.json $X/results/p1/ 2>/dev/null
for s in p1 p1h; do [ -d $X/results/p1/$s ] && { mkdir -p $X/results/p1/$s; }; done
{ echo "## $(date -Is) helper126: $*"; for s in p1 p1h; do [ -d $X/results/p1/$s ] && { echo "### results/p1/$s"; python3 $X/code/sum126.py $X/results/p1/$s; }; done
  echo "### kernel benches"; python3 $X/code/sum126.py $X/results/p1 | sed -n '/^#### bench126/,$p'; } > $X/results/p1/summary.md 2>&1
{ echo; echo "### helper 집계 (자동, $(date '+%m-%d %H:%M'); 해석 없음, 표만)"; cat $X/results/p1/summary.md; } >> $X/report.md
echo "{\"run_id\": \"E-0126-p1-helper\", \"event\": \"end\", \"status\": \"done\", \"end\": $(date +%s), \"note\": \"results/p1/summary.md written, appended to report.md\"}" >> $J

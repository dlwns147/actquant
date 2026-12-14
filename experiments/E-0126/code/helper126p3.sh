#!/bin/bash
# E-0126 p3 helper (login node, nohup): waits until every listed Slurm job left the queue with an end line in jobs.jsonl (and, with --race,
# the E-0126-p3-race end line: gs15 GPU 7 stages done + pulled), 14 h max; copies /data-store1/.../E-0126/p3 (no .pt, no code*) ->
# results/p3/slurm, writes results/p3/summary_<tag>.md (sum126p3.py), appends it to report.md, end line run_id E-0126-p3-helper-<tag>.
# usage: bash helper126p3.sh <tag> [--race] <run_id:slurm_id> ...  |  --test <run_id:slurm_id> ...
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0126; A=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0126; J=$X/jobs.jsonl
done1() { local rid=${1%%:*} sid=${1##*:}; [ -z "$(squeue -h -j $sid 2>/dev/null)" ] && grep -q "\"run_id\": \"$rid\", \"event\": \"end\"" $J; }
if [ "$1" = --test ]; then shift; for p in "$@"; do done1 $p && echo "$p done" || echo "$p not done"; done
  grep -q -E '"run_id": "E-0126-p3-race", "event": "end", "status": "(done|timeout)"' $J && echo "race ended" || echo "race running"; exit 0; fi
TAG=$1; shift; RACE=0; [ "$1" = --race ] && { RACE=1; shift; }
t0=$(date +%s)
while :; do left=0; for p in "$@"; do done1 $p || left=$((left + 1)); done
  [ $RACE = 1 ] && ! grep -q -E '"run_id": "E-0126-p3-race", "event": "end", "status": "(done|timeout)"' $J && left=$((left + 1))
  [ $left = 0 ] && break
  [ $(( $(date +%s) - t0 )) -gt 50400 ] && { echo "timeout, $left left"; break; }; sleep 120; done
mkdir -p $X/results/p3/slurm; rsync -a --exclude '*.pt' --exclude 'code*' --exclude vcode $A/p3/ $X/results/p3/slurm/
for f in $A/logs/p3v_*.log; do [ -e "$f" ] && cp "$f" $X/results/logs/; done
{ echo "## $(date -Is) helper126p3 $TAG: $*"; python3 $X/code/sum126p3.py $X/results/p3/slurm $X/results/gs15/p3 $X/results/logs; } > $X/results/p3/summary_$TAG.md 2>&1
{ echo; echo "### helper 집계 p3 $TAG (자동, $(date '+%m-%d %H:%M'); 해석 없음, 표만)"; cat $X/results/p3/summary_$TAG.md; } >> $X/report.md
echo "{\"run_id\": \"E-0126-p3-helper-$TAG\", \"event\": \"end\", \"status\": \"done\", \"end\": $(date +%s), \"note\": \"results/p3/summary_$TAG.md, appended to report.md\"}" >> $J

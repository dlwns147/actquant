#!/bin/bash
# E-0118 p6 finisher (run from anywhere; one line per 120 s poll):
#  1. smokes p6smk_hp / p6smk_zt (both H200): once one is RUNNING, the other is cancelled if still PENDING (exact job ids from jobs.jsonl);
#     a failed smoke (SMOKE_FAIL marker or chk FAIL) cancels the 4 chains and stops.
#  2. waits until the 4 chains p6c0..p6c3 have left the queue (end lines are written by vllm_job.sbatch), printing cells done / 52.
#  3. waits for the p5 accuracy rows (process/helpers/E-0118-post118p5.log ends with 'done'; results/gs15/pilot5/per_unit.jsonl); if they are
#     not there yet, writes an interim analysis (p1-p3 cells only) and keeps waiting.
#  4. known-answer pairs (chk118p6 pair), ana118p6 -> results/p6/ana118p6.json + results/probes/p6_tables.md, copies the cell logs and
#     the per-cell info to results/p6/, removes the temp files (smoke outputs, kernel-plan copies, lock, chains.json).
#  usage: bash post118p6.sh
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0118; A=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0118; D=p6/h200; JL=$X/jobs.jsonl
P5LOG=/login2-data/leesangjun/SJ/actquant/rloop/process/helpers/E-0118-post118p5.log; PY=python3
jid() { grep "\"run_id\": \"$1\", \"event\": \"submitted\"" $JL | tail -1 | grep -o 'slurm:[0-9]*' | cut -d: -f2; }
st() { squeue -h -j $1 -o %T 2>/dev/null; }
S1=$(jid p6smk_hp); S2=$(jid p6smk_zt); C="$(jid p6c0) $(jid p6c1) $(jid p6c2) $(jid p6c3)"; echo "[post118p6] smokes $S1 $S2 chains $C"
cancelled=0
while true; do
  a=$(st $S1); b=$(st $S2)
  if [ $cancelled = 0 ]; then
    if [ "$a" = RUNNING ] && [ "$b" = PENDING ]; then scancel $S2; cancelled=1; echo "{\"run_id\": \"p6smk_zt\", \"event\": \"cancelled\", \"slurm\": \"$S2\", \"why\": \"p6smk_hp started first\"}" >> $JL; fi
    if [ "$b" = RUNNING ] && [ "$a" = PENDING ]; then scancel $S1; cancelled=1; echo "{\"run_id\": \"p6smk_hp\", \"event\": \"cancelled\", \"slurm\": \"$S1\", \"why\": \"p6smk_zt started first\"}" >> $JL; fi
  fi
  if [ -e $A/$D/SMOKE_FAIL ]; then echo "[post118p6] $(date -Is) SMOKE FAILED -> cancel chains $C"; scancel $C; for c in 0 1 2 3; do echo "{\"run_id\": \"p6c$c\", \"event\": \"cancelled\", \"why\": \"smoke failed\"}" >> $JL; done; tail -5 $A/logs/p6smoke_chk.log 2>/dev/null; exit 1; fi
  q=$(for j in $C; do st $j; done | paste -sd,); n=$(ls $A/$D/cells/*.pt 2>/dev/null | wc -l)
  echo "[post118p6] $(date -Is) smokes ${a:-gone}/${b:-gone} teacher $([ -e $A/$D/teacher_A0.pt ] && echo yes || echo no) chains [$q] cells $n/52"
  [ -e $A/$D/teacher_A0.pt ] && [ -z "$q" ] && break
  [ -z "$a$b$q" ] && [ ! -e $A/$D/teacher_A0.pt ] && { echo "[post118p6] nothing queued and no teacher -> stop"; exit 2; }
  sleep 120
done
mkdir -p $X/results/p6/logs $X/results/probes
for p in "ALL32f_m128 PK_m128" "PKref_m192 PK_m192"; do set -- $p; [ -e $A/$D/cells/$1.pt ] && [ -e $A/$D/cells/$2.pt ] && $PY $X/code/chk118p6.py pair $A/$D/cells/$1.pt $A/$D/cells/$2.pt 1e-6 2>&1 | tail -2 | tee -a $X/results/p6/known_answer.txt; done
$PY $X/code/chk118p6.py smoke $A/$D/smoke/T.pt $A/$D/smoke/A0.pt $A/$D/smoke/PK80.pt $A/$D/smoke/S20_80.pt $A/$D/smoke/SPK80.pt > $X/results/p6/smoke_check.txt 2>&1
PU=$X/results/gs15/pilot/per_unit.jsonl,$X/results/gs15/pilot2/per_unit.jsonl,$X/results/gs15/pilot3/per_unit.jsonl
while true; do
  if tail -1 $P5LOG 2>/dev/null | grep -q 'done' && [ -s $X/results/gs15/pilot5/per_unit.jsonl ]; then
    $PY $X/code/ana118p6.py $A/$D $A/$D/teacher_A0.pt $PU,$X/results/gs15/pilot5/per_unit.jsonl $X/results/p6/ana118p6.json $X/results/probes/p6_tables.md | cut -c1-600; break
  fi
  [ -e $X/results/probes/p6_tables_interim.md ] || $PY $X/code/ana118p6.py $A/$D $A/$D/teacher_A0.pt $PU $X/results/p6/ana118p6_interim.json $X/results/probes/p6_tables_interim.md | cut -c1-600
  echo "[post118p6] $(date -Is) waiting for p5 accuracy rows ($(tail -1 $P5LOG 2>/dev/null | cut -c1-120))"; sleep 120
done
grep -h '\[p6\] FAIL\|EXIT\|START' /data-store1/leesangjun/SSD/SJ/actquant_rloop/slurm_logs/aqrl_E0118_p6*.out > $X/results/p6/slurm_lines.txt 2>/dev/null
cp $A/logs/p6_*.log $A/logs/p6smoke_*.log $X/results/p6/logs/ 2>/dev/null
rm -rf $A/$D/smoke $A/$D/lock $A/$D/cells/e67_* $A/$D/chains.json $A/p6/e67 $A/plans/plans_p5 && echo "[post118p6] temp files removed (smoke outputs, kernel-plan copies, lock, chains.json, e67 plan copy)"
echo "[post118p6] done $(date -Is)"

#!/bin/bash
# E-0118 p6 submission (run from the project root): one smoke+teacher job in each H200 pool (H200 add_hpgpu, H200-ZT zt; same GPU type) with a
# start lock (the first to start runs, the other exits 0 at once), then 4 cell chains (2 per pool) that depend on either smoke (afterok:A?afterok:B)
# and wait for the teacher file (or the SMOKE_FAIL marker) before their first cell.  Prints the job ids.  usage: bash sub118p6.sh
set -u
X=experiments/E-0118; D=p6/h200; JL=$X/jobs.jsonl
PRE='export E67=/SSD/actquant_rloop/E-0118/p6/e67; D='$D'; mkdir -p $D/cells $D/smoke logs;'
SMK=$PRE' mkdir $D/lock 2>/dev/null || { echo "[p6] lock held by the other smoke"; exit 0; }; J="python -u code/jsd118.py --traces p6/traces118p6.json --n 8 --tmax 1024"; S32="env E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=400"; { $J --arm A0 --teacher --out $D/smoke/T.pt > logs/p6smoke_T.log 2>&1 && $J --arm A0 --teacher-file $D/smoke/T.pt --out $D/smoke/A0.pt > logs/p6smoke_A0.log 2>&1 && $J --arm PK --mb 80 --teacher-file $D/smoke/T.pt --out $D/smoke/PK80.pt > logs/p6smoke_PK80.log 2>&1 && $S32 $J --arm SPK --sched-arm S20 --s32 plans/plan_S20.pt --mb 80 --teacher-file $D/smoke/T.pt --out $D/smoke/S20_80.pt > logs/p6smoke_S20.log 2>&1 && $J --arm SPK --mb 80 --teacher-file $D/smoke/T.pt --out $D/smoke/SPK80.pt > logs/p6smoke_SPK80.log 2>&1 && python code/chk118p6.py smoke $D/smoke/T.pt $D/smoke/A0.pt $D/smoke/PK80.pt $D/smoke/S20_80.pt $D/smoke/SPK80.pt > logs/p6smoke_chk.log 2>&1 && python -u code/jsd118.py --arm A0 --traces p6/traces118p6.json --teacher --out $D/teacher_A0.pt > logs/p6_teacher.log 2>&1; } || { touch $D/SMOKE_FAIL; exit 5; }'
WAIT='for i in $(seq 360); do [ -e $D/teacher_A0.pt ] && break; [ -e $D/SMOKE_FAIL ] && { echo "[p6] smoke failed"; exit 6; }; sleep 10; done; [ -e $D/teacher_A0.pt ] || exit 7;'
sub() { # sub <rid> <part> <qos> <time> <cmd> [dep]
  local d=""; [ -n "${6:-}" ] && d="--dependency=$6"
  local j=$(sbatch --parsable -J aqrl_E0118_$1 -p $2 -q $3 -t $4 $d --export=ALL,E=E-0118,RID=$1,ENVF=env118v.sh,CMD64=$(echo "$5" | base64 -w0) tools/slurm/vllm_job.sbatch)
  echo "{\"run_id\": \"$1\", \"event\": \"submitted\", \"where\": \"slurm:$j\", \"partition\": \"$2\", \"dep\": \"${6:-}\", \"what\": \"$7\"}" >> $JL; echo $j; }
S1=$(sub p6smk_hp H200 add_hpgpu 01:30:00 "$SMK" "" "p6 smoke (8 traces x 1024: A0 teacher, A0-as-student, PK@80, S20@80, SPK@80, chk118p6) + full A0 teacher, lock p6/h200/lock")
S2=$(sub p6smk_zt H200-ZT zt 01:30:00 "$SMK" "" "same as p6smk_hp in the other H200 pool (first to start runs)")
F=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0118/$D/chains.json; mkdir -p $(dirname $F); python3 $X/code/p6chains.py $D 4 > $F || exit 1
for c in 0 1 2 3; do
  CC=$(python3 -c "import json,sys; d=json.load(open('$F')); print('; '.join(d['chains'][$c]))")
  if [ $c -lt 2 ]; then P=H200; Q=add_hpgpu; else P=H200-ZT; Q=zt; fi
  sub p6c$c $P $Q 03:30:00 "$PRE $WAIT $CC" "afterok:$S1?afterok:$S2" "p6 JSD cell chain $c ($(python3 -c "import json; print(len(json.load(open('$F'))['chains'][$c]))") cells, p6chains.py)" > /dev/null
done
echo "smokes $S1 $S2"; squeue -u $USER -h -o "%i %j %P %T %r" | grep p6

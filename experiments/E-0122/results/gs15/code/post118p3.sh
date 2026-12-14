#!/bin/bash
# E-0118 p3 finisher (copy-edit of post118p2.sh). Phase A: as each first-round chain ends (E-0118-p3c-g{0,1,2,4,5} = ALL16 cells; E-0118-p3-diag505d
# on GPU 7), start that GPU's ALL32 cell (E-0118-p3d-g<gpu>; GPU 7 also the ALL16 160 MB k 2 cell). Phase B: when all six p3d chains have end
# events, score pilot3 rows (score118, finalize87), run ana118p3 over p1 pilot + pilot2 + pilot3 per_unit, pull to results/gs15, append the gs15
# end events of p3 to experiments/E-0118/jobs.jsonl, write results/probes/p3_tables.md (128 / 160 MB), remove gs15 caches.
# ALL32: 368 shadow rows (vLLM gives each request one state slot per GDN layer group, 3 groups -> 3 rows per request, 120 requests
# = 360) x 32 heads x 64 KiB = 18.5 GB outside vLLM -> util 0.78 (argparse: the later --util wins over R's 0.85).
# ALL32f = ALL32 with E118_S32_ROW0FIX=1 (plan_ALL32f.pt = a byte copy of plan_ALL32.pt, only for the row label); GPU 7 first runs the
# diag505 check with the fix (ALL32 solo / second).
# One ssh per 60 s poll; every poll prints one line.  usage: bash post118p3.sh
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0118; SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"
RS="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none"
R='python -u code/run118.py --items items/pilot118.json --out pilot3 --max-seqs 96 --util 0.85 --arm SPK'
A32(){ echo "E118_S32_SKIPINIT=1 E118_S32_ROWS=368 $R --util 0.78 --sched-arm PK --s32 plans/plan_ALL32.pt --mb $1 --k $2 --tag ALL32m$1k$2"; }
A32f(){ echo "E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=369 $R --util 0.78 --sched-arm PK --s32 plans/plan_ALL32f.pt --mb $1 --k $2 --tag ALL32fm$1k$2"; }
DF="mkdir -p diag505d; for v in solo second; do E118_S32_ROW0FIX=1 E118_S32_ROWS=160 python -u code/diag505.py --arm ALL32 --variant \$v --out diag505d/ALL32fix_\$v.pt > diag505d/ALL32fix_\$v.log 2>&1; echo rc \$? ALL32fix \$v; done"
A16(){ echo "$R --sched-arm ALL16 --s32 plans/plan_ALL16.pt --mb $1 --k $2 --tag ALL16m$1k$2"; }
declare -A FIRST=([0]=E-0118-p3c-g0 [1]=E-0118-p3c-g1 [2]=E-0118-p3c-g2 [4]=E-0118-p3c-g4 [5]=E-0118-p3c-g5 [7]=E-0118-p3-diag505d)
declare -A CMD=([0]="$(A32 128 0); $(A32f 128 0)" [1]="$(A32 128 1); $(A32f 128 1)" [2]="$(A32 128 2); $(A32f 128 2)" [4]="$(A32 160 0); $(A32f 160 0)" [5]="$(A32 160 1); $(A32f 160 1)"
                [7]="$DF; $(A32 160 2); $(A16 160 2); $(A32f 160 2)")
declare -A DONE=()
for g in "${!FIRST[@]}"; do $SSH "test -e /SSD/actquant_rloop/E-0118/logs/E-0118-p3d-g$g.log" && DONE[$g]=1; done
while [ ${#DONE[@]} -lt ${#FIRST[@]} ]; do
  ends=$($SSH "grep '\"event\": \"end\"' /SSD/actquant_rloop/E-0118/jobs.jsonl | grep -o 'E-0118-p3[^\"]*'")
  for g in "${!FIRST[@]}"; do
    [ -n "${DONE[$g]}" ] && continue
    if echo "$ends" | grep -qx "${FIRST[$g]}"; then bash $X/code/x118.sh run E-0118-p3d-g$g $g "${CMD[$g]}" && DONE[$g]=1; fi
  done
  echo "[post118p3] $(date -Is) phase A: ALL32 chains started ${#DONE[@]}/${#FIRST[@]} (${!DONE[*]})"
  [ ${#DONE[@]} -lt ${#FIRST[@]} ] && sleep 60
done
while true; do
  n=$($SSH "grep -c '\"run_id\": \"E-0118-p3d-g[0-9]\", \"event\": \"end\"' /SSD/actquant_rloop/E-0118/jobs.jsonl")
  echo "[post118p3] $(date -Is) phase B: ALL32 chains ended ${n:-0}/6"
  [ "${n:-0}" -ge 6 ] && break
  sleep 60
done
$SSH "docker exec aqrl_main bash -c 'source /SSD/actquant_rloop/E-0118/code/env118s.sh; cd \$TF5; X=/SSD/actquant_rloop/E-0118; python \$X/code/score118.py \$(ls \$X/pilot3/*_pm.jsonl | paste -sd,) --out \$X/pilot3/per_unit.jsonl 2>&1 | tail -1; cd \$X; python code/ana118p3.py pilot/per_unit.jsonl,pilot2/per_unit.jsonl,pilot3/per_unit.jsonl items/pilot118.json \"pilot/timing_*,pilot2/timing_*,pilot3/timing_*\" ana118p3.json > ana118p3.txt 2>&1; tail -3 ana118p3.txt'"
mkdir -p $X/results/gs15/pilot3
rsync -a --exclude 'e67_*' --exclude '*_pm.jsonl' -e "$RS" gs02-gs15:/SSD/actquant_rloop/E-0118/pilot3/ $X/results/gs15/pilot3/
rsync -a -e "$RS" gs02-gs15:/SSD/actquant_rloop/E-0118/ana118p3.json gs02-gs15:/SSD/actquant_rloop/E-0118/ana118p3.txt $X/results/gs15/
rsync -a -e "$RS" gs02-gs15:/SSD/actquant_rloop/E-0118/logs/ $X/results/gs15/logs/
$SSH "grep 'E-0118-p3' /SSD/actquant_rloop/E-0118/jobs.jsonl | grep '\"end\"'" | while read -r l; do grep -qF "$l" $X/jobs.jsonl || echo "$l" >> $X/jobs.jsonl; done
echo "[post118p3] done $(date -Is)"
python3 $X/code/tab118p3.py $X/results/gs15/ana118p3.json 128,160 > $X/results/probes/p3_tables.md && echo "[post118p3] tables -> results/probes/p3_tables.md"
$SSH "docker exec aqrl_main bash -c 'cd /SSD/actquant_rloop/E-0118 && rm -rf triton vllm_cache pilot3/e67_* diag505/e67_* oracle_ALL16/e67 oracle_ALL16/dump_K3S5.pt'" && echo "[post118p3] gs15 caches / kernel-plan copies / oracle dump removed"

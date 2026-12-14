#!/bin/bash
# E-0125 p1 job chain on ONE gs15 GPU (inside aqrl_main): chain125.sh <gpu> <stage ...>; each stage = one job125.sh job (jobs.jsonl lines, logs/<rid>.log).
# stages: tokS30 | acc30x (S30@160 k 3,4,5: fq + old path, scored) | jsd30 (old / fq PK-S30@160) | jsd (4 runs: old / fq x PK-S20 / K3-S20 @128, 64 p6 traces) | acc (S20@128, S30@160 x k 1, 2 on fq) | score
G=$1; shift; cd /SSD/actquant_rloop/E-0125
R="python -u code/run125.py --items /SSD/actquant_rloop/E-0118/items/pilot118.json --cap 16384 --max-seqs 96 --util 0.85"
OLD="E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=400 E121_S32_RECLAIM=dead"
J="python -u code/jsd125.py --traces p6/traces64.json --teacher-file p6/teacher64.pt --arm SPK --sched-arm S20 --s32 plans/plan_S20.pt --mb 128"
run() { bash code/job125.sh "$@"; }
for st in "$@"; do case $st in
  tokS20) run E-0125-p1-tok-S20m128-fq $G "mkdir -p fq/tok && E125_FQ=1 $R --kv PK --state S20 --s32 plans/plan_S20.pt --mb 128 --k 0 --out fq/tok --tag PK-S20-m128-fq";;
  tokS30) run E-0125-p1-tok-S30m160-fq $G "mkdir -p fq/tok && E125_FQ=1 $R --kv PK --state S30 --s32 plans/plan_S30.pt --mb 160 --k 0 --out fq/tok --tag PK-S30-m160-fq";;
  jsd) mkdir -p jsd
       run E-0125-p1-jsd-fq-PK-S20m128 $G "E125_FQ=1 $J --kv PK --out jsd/fq_PK_S20_m128.pt"
       run E-0125-p1-jsd-old-PK-S20m128 $G "$OLD $J --kv PK --out jsd/old_PK_S20_m128.pt"
       run E-0125-p1-jsd-fq-K3-S20m128 $G "E125_FQ=1 $J --kv K3 --out jsd/fq_K3_S20_m128.pt"
       run E-0125-p1-jsd-old-K3-S20m128 $G "$OLD $J --kv K3 --out jsd/old_K3_S20_m128.pt";;
  jsd30) mkdir -p jsd; J30="python -u code/jsd125.py --traces p6/traces64.json --teacher-file p6/teacher64.pt --arm SPK --sched-arm S30 --s32 plans/plan_S30.pt --mb 160"
       run E-0125-p1-jsd-fq-PK-S30m160 $G "E125_FQ=1 $J30 --kv PK --out jsd/fq_PK_S30_m160.pt"
       run E-0125-p1-jsd-old-PK-S30m160 $G "$OLD $J30 --kv PK --out jsd/old_PK_S30_m160.pt";;
  acc) for k in 1 2; do
         run E-0125-p1-acc-S20m128k$k-fq $G "mkdir -p fq/acc && E125_FQ=1 $R --kv PK --state S20 --s32 plans/plan_S20.pt --mb 128 --k $k --out fq/acc --tag PK-S20-m128k$k-fq"
         run E-0125-p1-acc-S30m160k$k-fq $G "mkdir -p fq/acc && E125_FQ=1 $R --kv PK --state S30 --s32 plans/plan_S30.pt --mb 160 --k $k --out fq/acc --tag PK-S30-m160k$k-fq"
       done;;
  acc30x) for k in 3 4 5; do
         run E-0125-p1-acc-S30m160k$k-fq $G "mkdir -p fq/acc && E125_FQ=1 $R --kv PK --state S30 --s32 plans/plan_S30.pt --mb 160 --k $k --out fq/acc --tag PK-S30-m160k$k-fq"
         run E-0125-p1-acc-S30m160k$k-old $G "mkdir -p old/acc && E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=520 E121_S32_RECLAIM=dead $R --kv PK --state S30 --s32 plans/plan_S30.pt --mb 160 --k $k --out old/acc --tag PK-S30-m160k$k-old; rm -rf old/acc/e67_*"
         (source code/env125s.sh; for t in fq/acc/PK-S30-m160k$k-fq old/acc/PK-S30-m160k$k-old; do python code/score121.py ${t}_pm.jsonl --out ${t}_pu.jsonl; done) >> logs/score125.log 2>&1
       done;;
  score) (source code/env125s.sh; cd /SSD/actquant_rloop/E-0125 && for f in fq/tok/*_pm.jsonl fq/acc/*_pm.jsonl; do python code/score121.py $f --out ${f%_pm.jsonl}_pu.jsonl; done) > logs/score125.log 2>&1
         echo "{\"run_id\": \"E-0125-p1-score\", \"event\": \"end\", \"status\": \"done\", \"t\": $(date +%s)}" >> jobs.jsonl;;
esac; done
echo "[chain125] done $* $(date +%T)"

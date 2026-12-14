#!/bin/bash
# E-0121 p1b gs15 worker (inside aqrl_main): wk121.sh <worker id> <gpu> [pre]. cwd /SSD/actquant_rloop/E-0121, CUDA_VISIBLE_DEVICES set by the caller.
# pre = this worker first runs anchors121.sh + refit121.sh (kvcal, trace anchors, fit121b, joint plans). Then every worker pulls cells from code/cells121g.txt
# (lock dir lock/<cell>; <= 2 attempts per cell; B cells (Kmix, JNT) wait for anchors/REFIT_DONE). One line per idle poll.
W=$1; G=$2; source /SSD/actquant_rloop/E-0121/code/env121g.sh; cd /SSD/actquant_rloop/E-0121 || exit 1
J=/SSD/actquant_rloop/E-0121/jobs_gs15.jsonl; mkdir -p lock tries logs grid
ev() { echo "{\"run_id\": \"$1\", \"exp\": \"E-0121\", \"event\": \"$2\", \"t\": $(date +%s), \"worker\": \"$W\", \"gpu\": $G, \"gpu_type\": \"RTX PRO 6000\"$3}" >> $J; }
tag() { IFS=: read kv st m <<< "$1"; [ $kv = JNT ] && echo JNT-JNT || echo $kv-$st; }
isdone() { local f=grid/m${1##*:}/pu_$(tag $1).jsonl; [ -f $f ] && [ "$(wc -l < $f)" = 360 ]; }
if [ "$3" = pre ]; then
  ev anchors started; s=$(date +%s); bash code/anchors121.sh > logs/anchors.log 2>&1; ev anchors end ", \"rc\": $?, \"start\": $s, \"end\": $(date +%s)"
  ev refit started; s=$(date +%s); bash code/refit121.sh > logs/refit.log 2>&1; ev refit end ", \"rc\": $?, \"start\": $s, \"end\": $(date +%s)"
fi
while :; do
  left=0; ran=0
  for c in $(cat code/cells121g.txt); do
    isdone $c && continue
    n=$(cat tries/${c//:/_} 2>/dev/null || echo 0); [ $n -ge 2 ] && continue
    left=1
    case $c in Kmix:*|JNT:*) [ -f anchors/REFIT_DONE ] && [ -f plans/kv_mix35.json ] || continue;; esac
    mkdir lock/${c//:/_} 2>/dev/null || continue
    echo $((n+1)) > tries/${c//:/_}; rid=g-${c//:/_}-t$((n+1)); ev $rid started; s=$(date +%s)
    bash code/grid121.sh $c > logs/$rid.log 2>&1; rc=$?
    ev $rid end ", \"rc\": $rc, \"start\": $s, \"end\": $(date +%s), \"rows360\": $(isdone $c && echo true || echo false)"
    rmdir lock/${c//:/_}; ran=1
    echo "[wk121 $W] $(date +%m-%d\ %T) $c rc $rc done=$(isdone $c && echo y || echo n)"
  done
  [ $left = 0 ] && break
  [ $ran = 0 ] && { echo "[wk121 $W] $(date +%m-%d\ %T) idle, waiting for refit"; sleep 120; }
done
echo "[wk121 $W] all cells finished $(date +%T)"

#!/bin/bash
# E-0091 rev 6 dense-uniform lane (one per GPU, inside job.sh dense6): timing units (fp16 / w4kv4 / w4kv2, 8 timing items per cell, rerun on engine93)
# from a shared queue -> barrier (all lanes' timing done) -> plan6.py (n from timing only; also budgets the knap / grid and hybrid arms) -> rest units
# of the three uniform arms from a shared queue in plan6.json's order, each with plan6.json's timeout. Never finalizes (knap / grid / hybrid come later).
#   bash lane6.sh <nlanes>        (CUDA_VISIBLE_DEVICES set by job.sh)
E91=/SSD/actquant_rloop/work/rloop/experiments/E-0091; R=/SSD/actquant_rloop/E-0091/raw6; NL=$1; G=$CUDA_VISIBLE_DEVICES; mkdir -p $R; rc=0
claim() {
  local q=$1; shift
  ( flock 9; for u in "$@"; do grep -qx "$u" $R/q_$q.claimed 2>/dev/null || { echo "$u" >> $R/q_$q.claimed; echo "$u"; break; }; done ) 9>$R/q_$q.lock
}
unit() {    # unit <dense:arm> <sel> <timeout s>
  local x=${1#*:}
  echo "[lane g$G] $(date -u +%T) start $1 $2 (timeout $3)"
  (source $E91/code/env_dense6.sh; cd $TF5; timeout $3 python -u $E91/code/run91d.py --arm $x --out $R --sel $2 --B 32 --mem_gib 88)
  local r=$?; echo "[lane g$G] $(date -u +%T) end $1 $2 rc=$r"; return $r
}
TU="dense:fp16 dense:w4kv2 dense:w4kv4"
while u=$(claim timing $TU); [ -n "$u" ]; do unit $u timing 3600 || rc=1; done
touch $R/timing_done.g$G
for i in $(seq 240); do [ $(ls $R/timing_done.g* 2>/dev/null | wc -l) -ge $NL ] && break; sleep 30; done
flock $R/plan.lock python3 $E91/code/plan6.py $R || { echo "plan6 failed"; exit 1; }
RU=$(python3 -c "import json; p=json.load(open('$E91/results/plan6.json')); print(' '.join(u for u in p['rest_order'] if u in ('dense:fp16','dense:w4kv4','dense:w4kv2')))")
while u=$(claim rest $RU); [ -n "$u" ]; do
  T=$(python3 -c "import json; print(json.load(open('$E91/results/plan6.json'))['unit_timeout']['$u'])"); unit $u rest $T || rc=1
done
exit $rc

#!/bin/bash
# E-0091 rev 5 lane (one per GPU, runs inside job.sh): timing units from a shared queue -> barrier (all lanes' timing done) -> plan5.py (n from
# timing only; first lane writes it) -> rest units from a shared queue in plan.json's order, each with plan.json's timeout -> finalize.
#   bash lane5.sh <nlanes>        (CUDA_VISIBLE_DEVICES set by job.sh)
E91=/SSD/actquant_rloop/work/rloop/experiments/E-0091; R=/SSD/actquant_rloop/E-0091/raw5; NL=$1; G=$CUDA_VISIBLE_DEVICES; mkdir -p $R; rc=0
claim() {   # claim <queue> <units...>: print the first unclaimed unit (flock'd), nothing if none left
  local q=$1; shift
  ( flock 9; for u in "$@"; do grep -qx "$u" $R/q_$q.claimed 2>/dev/null || { echo "$u" >> $R/q_$q.claimed; echo "$u"; break; }; done ) 9>$R/q_$q.lock
}
unit() {    # unit <model:arm> <sel> <timeout s>
  local m=${1%%:*} x=${1#*:}
  echo "[lane g$G] $(date -u +%T) start $1 $2 (timeout $3)"
  if [ $m = dense ]; then (source $E91/code/env_dense.sh; cd $TF5; timeout $3 python -u $E91/code/run5d.py --arm $x --out $R --sel $2 --B 24 --mem_gib 88)
  else (source $E91/code/env_hybrid.sh; cd $TF5; timeout $3 python -u $E91/code/run5h.py --arm $x --out $R --sel $2 --bs_a 4 --bs_b 16 --mem_gib 88); fi
  local r=$?; echo "[lane g$G] $(date -u +%T) end $1 $2 rc=$r"; return $r
}
TU="dense:fp16 hybrid:fp dense:w4kv2 hybrid:kv2 dense:w4kv4 hybrid:kv4 dense:knap5.155 dense:grid5.155"
while u=$(claim timing $TU); [ -n "$u" ]; do unit $u timing 3600 || rc=1; done
touch $R/timing_done.g$G
for i in $(seq 480); do [ $(ls $R/timing_done.g* 2>/dev/null | wc -l) -ge $NL ] && break; sleep 30; done
flock $R/plan.lock python3 $E91/code/plan5.py $R || { echo "plan5 failed"; exit 1; }
RU=$(python3 -c "import json; print(' '.join(json.load(open('$E91/results/plan.json'))['rest_order']))")
while u=$(claim rest $RU); [ -n "$u" ]; do
  T=$(python3 -c "import json; print(json.load(open('$E91/results/plan.json'))['unit_timeout']['$u'])"); unit $u rest $T || rc=1
done
flock $E91/results/.finlock bash $E91/code/finalize.sh
exit $rc

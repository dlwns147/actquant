#!/bin/bash
# E-0091 fix round 7 dense-uniform REST lane (one per GPU, inside job.sh dense6): units dense:fp16 / w4kv4 / w4kv2 from a shared queue in plan6.json's order,
# n per cell from plan6.json (unchanged), packed arms on engine93s, fp16 on engine93 'fp'. Timing pilot (engine93) already done in raw6. Never finalizes.
E91=/SSD/actquant_rloop/work/rloop/experiments/E-0091; R=/SSD/actquant_rloop/E-0091/raw6; G=$CUDA_VISIBLE_DEVICES; rc=0
claim() { local q=$1; shift; ( flock 9; for u in "$@"; do grep -qx "$u" $R/q_$q.claimed 2>/dev/null || { echo "$u" >> $R/q_$q.claimed; echo "$u"; break; }; done ) 9>$R/q_$q.lock; }
RU=$(python3 -c "import json; p=json.load(open('$E91/results/plan6.json')); print(' '.join(u for u in p['rest_order'] if u in ('dense:fp16','dense:w4kv4','dense:w4kv2')))")
while u=$(claim rest7 $RU); [ -n "$u" ]; do
  T=$(python3 -c "import json; print(json.load(open('$E91/results/plan6.json'))['unit_timeout']['$u'])"); x=${u#*:}
  echo "[lane7 g$G] $(date -u +%T) start $u (timeout $T)"
  (source $E91/code/env_dense6.sh; cd $TF5; timeout $T python -u $E91/code/run91d.py --arm $x --out $R --sel rest --B 72 --mem_gib 88)
  r=$?; echo "[lane7 g$G] $(date -u +%T) end $u rc=$r"; [ $r = 0 ] || rc=1
done
exit $rc

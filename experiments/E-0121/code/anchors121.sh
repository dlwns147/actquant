#!/bin/bash
# E-0121 p1 job A (one H200): (2) kvcal121 -> Kmix plans; (3) trace anchors (teacher A0, KV plans, state plans, noise, K3+S20) -> fit121 -> joint plans.
# cwd /SSD/actquant_rloop/E-0121 (env121v.sh). Each step logs to anchors/logs; a failed step does not stop the later independent ones.
S=anchors; mkdir -p $S/logs; export TRITON_CACHE_DIR=/tmp/triton
f() { echo "== $(date +%T) $1"; shift; "$@" > $S/logs/$TAG.log 2>&1; echo "rc $? $(grep -h '\[run121\] trace\|jsd_mean\|whole' $S/logs/$TAG.log | tail -1 | cut -c1-400)"; }
T="--trace calib_ids.pt --max-seqs 32 --util 0.85 --out $S"
[ -f $S/kvcal121.pt ] || { TAG=kvcal f kvcal python -u code/kvcal121.py --ids calib_ids.pt --out $S/kvcal121.pt; }
python code/plan121.py kv $S/kvcal121.pt plans | tee $S/logs/plan_kv.log
[ -f $S/teacher.pt ] || { TAG=A0T f A0T python -u code/run121.py --kv NONE --state fp32 $T --teacher $S/teacher.pt --tag A0T; }
for a in A0J:NONE REF16T:REF16 K2T:K2 K3T:K3 K4T:K4; do TAG=${a%%:*}; f $TAG python -u code/run121.py --kv ${a##*:} --state fp32 $T --jsd $S/teacher.pt --tag $TAG; done
for m in 25 30 35; do TAG=kv_mix${m}T; f $TAG python -u code/run121.py --kv MIX --kvplan plans/kv_mix$m.json --state fp32 $T --jsd $S/teacher.pt --tag $TAG; done
TAG=SPKT f SPKT python -u code/run121.py --kv NONE --state SPK $T --jsd $S/teacher.pt --tag SPKT
export E118_S32_ROW0FIX=1 E118_S32_SKIPINIT=1 E118_S32_ROWS=128
for s in S15 S20 S30 ALL16; do TAG=${s}T f $TAG python -u code/run121.py --kv NONE --state $s --s32 plans/plan_$s.pt $T --jsd $S/teacher.pt --tag ${s}T; done
TAG=K3S20T f K3S20T python -u code/run121.py --kv K3 --state S20 --s32 plans/plan_S20.pt $T --jsd $S/teacher.pt --tag K3S20T
unset E118_S32_ROW0FIX E118_S32_SKIPINIT E118_S32_ROWS
python code/fit121.py $S $S/kvcal121.pt calib118.pt $E67/results/gga_plan.pt plans $S/fit121.json | tee $S/logs/fit.log
mkdir -p $S/joint121_plans; python code/plan121.py joint $S/kvcal121.pt calib118.pt $S/fit121.json code/reservation.json $S/joint121_plans 96,128,160 8192,16384 400 | tee $S/logs/joint.log
rm -rf $S/e67_* ; echo "== done $(date +%T)"

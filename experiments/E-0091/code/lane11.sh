#!/bin/bash
# E-0091 hybrid W4 arm lane: ./lane11.sh <arm: kv2p|kv3|kv4> [gpu candidates...]. Waits for an EMPTY GPU among the candidates (default 2 3 4 7; no compute process and < 1 GiB at two checks 300 s
# apart, mkdir lock), then smoke (4 items, cap 64, B 1 vs 2, must be identical) and, only if it passes, the full arm. kv4 first waits for E-0093's report to mark W4 + KV4 ready (step 13 verdict).
# Never co-locates. Resumable by item id. Writes its own jobs.jsonl lines (rules 4-6).
ARM=$1; shift; CAND=${*:-2 3 4 7}
X=/SSD/actquant_rloop/work/rloop/experiments/E-0091; J=$X/jobs.jsonl; LK=$X/results/logs; RID=E-0091-h11-$ARM; O=/SSD/actquant_rloop/E-0091/raw11; mkdir -p $LK $X/results/smoke $O
if [ $ARM = kv4 ]; then
  until grep -qiE 'W4 \+ KV4:? *\**:? *(ready|PASS)' /SSD/actquant_rloop/work/rloop/experiments/E-0093/report.md; do
    grep -qiE 'W4 \+ KV4:? *\**:? *(not ready|FAIL)' /SSD/actquant_rloop/work/rloop/experiments/E-0093/report.md && { echo "kv4 not ready per E-0093 report"; exit 3; }; sleep 120; done
fi
busy() { nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1)" && return 0
         [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1)" -ge 1024 ]; }
G=; until [ -n "$G" ]; do
  for g in $CAND; do busy $g && continue; [ -d $LK/gpu$g.lock ] && continue; sleep 300; busy $g && continue; mkdir $LK/gpu$g.lock 2>/dev/null || continue; G=$g; break; done
  [ -n "$G" ] || sleep 300
done
trap "rmdir $LK/gpu$G.lock" EXIT
export CUDA_VISIBLE_DEVICES=$G; source $X/code/env_hybrid_q.sh; cd $TF5
REV=$(cd $X; find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
s=$(date +%s); echo "START $s $(hostname) GPUS=$G"
echo "{\"run_id\": \"$RID\", \"event\": \"gpu\", \"gpu_ids\": [$G], \"where\": \"local:gpu$G\", \"host\": \"$(hostname -s)\", \"code_rev\": \"$REV\", \"t\": $s}" >> $J
rc=0
for b in 1 2; do timeout 1500 python -u $X/code/run91hq.py --arm $ARM --out $O/smoke --sel smoke --cap_override 64 --B $b --tag _B$b || rc=1; done
[ $rc = 0 ] && { python $X/code/smoke_cmp_hq.py $ARM $O/smoke || rc=2; }
[ $rc = 0 ] && timeout 21600 python -u $X/code/run91hq.py --arm $ARM --out $O --sel all --mem_gib 88; rc2=$?; [ $rc = 0 ] && rc=$rc2
e=$(date +%s); echo "EXIT $rc $e"
echo "{\"run_id\": \"$RID\", \"event\": \"end\", \"status\": \"$([ $rc = 0 ] && echo done || echo failed)\", \"rc\": $rc, \"start\": $s, \"end\": $e}" >> $J; exit $rc

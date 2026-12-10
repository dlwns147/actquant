#!/bin/bash
# E-0093 step 12 lane (one detached job): wait for an EMPTY GPU (no compute process and < 1 GiB, at two checks 300 s apart, mkdir lock),
# then: unit93sp3 on GPU -> smoke accept93sp3 knap5.155 (160 tokens, B 1 / 24) gated by check93sp3 -> accept93sp3 knap5.155 and
# grid5.155 (1,024 tokens, B 1 / 8 / 24 / 128) -> bench93sp3 at 16K B 24: sp3 vs sp2 on both cfgs (bit planes vs 10-per-word).
E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093; O=$E93/results/s12; LK=$E93/results/logs; J=$E93/jobs.jsonl; RID=${RID:-E-0093-s12lane}
busy() { nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1)" && return 0
         [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1)" -ge 1024 ]; }
G=
while [ -z "$G" ]; do
  for g in 0 1 2 3 4 5 6 7; do
    busy $g && continue; [ -d $LK/gpu$g.lock ] && continue
    sleep 300; busy $g && continue
    mkdir $LK/gpu$g.lock 2>/dev/null || continue
    G=$g; break
  done
  [ -n "$G" ] || sleep 300
done
trap "rmdir $LK/gpu$G.lock" EXIT
export CUDA_VISIBLE_DEVICES=$G; echo "lane $RID: GPU $G free at $(date -Is)"
echo "{\"run_id\": \"$RID\", \"event\": \"gpu\", \"gpu_ids\": [$G], \"where\": \"local:gpu$G\", \"t\": $(date +%s)}" >> $J
cd /SSD/actquant_rloop/work/search_tf5; source $E93/code/env.sh; mkdir -p $O/smoke
python -u $E93/code/unit93sp3.py cuda $O/smoke/unit_gpu.json || { echo "lane: unit FAILED"; exit 1; }
timeout 1800 python -u $E93/code/accept93sp3.py --cfg knap5.155 --Bs 1,24 --ntok 160 --out $O/smoke || { echo "lane: smoke FAILED (rc)"; exit 1; }
python $E93/code/check93sp3.py $O/smoke/knap5.155_summary.json > $O/smoke/check_knap.md; c=$?; cat $O/smoke/check_knap.md
[ $c = 0 ] || { echo "lane: smoke check FAILED, stop before the full acceptance"; exit 2; }
echo "lane: smoke passed $(date -Is)"
[ "${SMOKE_ONLY:-0}" = 1 ] && exit 0
rc=0
for c in knap5.155 grid5.155; do
  timeout 5400 python -u $E93/code/accept93sp3.py --cfg $c --Bs 1,8,24,128 --out $O || rc=1
  python $E93/code/check93sp3.py $O/${c}_summary.json > $O/check_$c.md || rc=1; echo "lane93sp3: accept $c rc $rc $(date -Is)"
done
for c in sp3:knap5.155 sp2:knap5.155 sp3:grid5.155 sp2:grid5.155; do
  timeout 1800 python -u $E93/code/bench93sp3.py --cell $c --Bs 24 --ctx 16384 --prof 1 --out $O/bench_${c/:/_}.json || rc=1; echo "lane93sp3: bench $c rc $rc $(date -Is)"
done
exit $rc

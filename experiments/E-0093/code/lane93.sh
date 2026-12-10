#!/bin/bash
# E-0093 step 5 lane (one GPU): waits for the first of GPUs 0 / 3 / 7 released by E-0090 phase A (its jobs.jsonl end line AND
# < 1 GiB used; checked every 300 s), records the GPU in jobs.jsonl, then
#   1. throughput: bench93.py w4kv2 (engine85 vs engine93 fake / packed) and fp16 (engine85 vs engine93 fp), B x ctx grid
#   2. hybrid smoke: hybrid93.py kv2 on E-0090's 2 smoke items, cap 2048 (stop here if it fails)
#   3. (e) hybrid93.py kv2 and kv4, E-0090 shard 0 (first 50 items), B = 50, cap 32768
#   4. cmp93.py vs E-0090's padded kv2_s0 / kv4_s0 rows (waits up to 4 h for them)
# Run by code/job.sh (cwd = tf5 tree). Exit code 0 only if every step succeeded.
E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093; J=$E93/jobs.jsonl; J90=/SSD/actquant_rloop/work/rloop/experiments/E-0090/jobs.jsonl
RAW90=/SSD/actquant_rloop/E-0090/raw; RAW93=/SSD/actquant_rloop/E-0093/raw
G=
while [ -z "$G" ]; do
  for g in 0 3 7; do
    grep -q "\"run_id\": \"E-0090-A-g$g\", \"event\": \"end\"" $J90 || continue
    m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g); [ "$m" -lt 1024 ] && { G=$g; break; }
  done
  [ -n "$G" ] || sleep 300
done
export CUDA_VISIBLE_DEVICES=$G
echo "lane93: GPU $G free at $(date -Is)"
echo "{\"run_id\": \"E-0093-lane\", \"event\": \"gpu\", \"gpu_ids\": \"$G\", \"where\": \"local:gpu$G\", \"t\": $(date +%s)}" >> $J
mkdir -p $E93/results/bench $E93/results/hyb $RAW93/hyb $RAW93/hyb_smoke
rc=0
( source $E93/code/env.sh; cd $TF5
  timeout 2400 python -u $E93/code/bench93.py --arm w4kv2 --engines e85,e93:fake,e93:packed --out $E93/results/bench/w4kv2.json || exit 1
  timeout 1800 python -u $E93/code/bench93.py --arm fp16 --engines e85,e93:fp --out $E93/results/bench/fp16.json ) || rc=1
echo "lane93: bench rc $rc $(date -Is)"
( source $E93/code/env_hybrid.sh
  timeout 1800 python -u $E93/code/hybrid93.py --arm kv2 --smoke --cap 2048 --out $RAW93/hyb_smoke ) || { echo "lane93: hybrid smoke FAILED"; exit 2; }
echo "lane93: hybrid smoke ok $(date -Is)"
( source $E93/code/env_hybrid.sh
  for arm in kv2 kv4; do timeout 7200 python -u $E93/code/hybrid93.py --arm $arm --shard 0 --bs 50 --out $RAW93/hyb || exit 1; done ) || rc=1
echo "lane93: hybrid rc $rc $(date -Is)"
for w in $(seq 48); do [ -f $RAW90/kv2_s0.info.json ] && [ -f $RAW90/kv4_s0.info.json ] && break; sleep 300; done
( source $E93/code/env_hybrid.sh
  python -u $E93/code/cmp93.py --fixed $RAW93/hyb --padded $RAW90 --out $E93/results/hyb ) || rc=1
echo "lane93: done rc $rc $(date -Is)"
exit $rc

#!/bin/bash
# E-0093 step 15 lane (one detached job). Waits (sleep 300 loop) for ONE empty GPU: no compute process, < 1 GB used, and no
# gpu<N>.lock in any experiment's results/logs; takes it with mkdir results/logs/gpu<N>.lock (released at exit).
# Then: unit93pg (GPU) -> smoke accept93pg (2 prompts, 200 tokens) gated by check93pg -> full accept93pg (8 prompts, 1,024 tokens,
# B 1 / 8 / 24, storage at s 0 / 200) -> bench93pg (B 24, 16K) -> bench93sw sw:w4kv2 / sw:w4kv4 at B 24. Outputs results/s15/.
E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093; X=/SSD/actquant_rloop/work/rloop/experiments; O=$E93/results/s15; LK=$E93/results/logs
mkdir -p $O/smoke; G=""
while [ -z "$G" ]; do
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
  while IFS=, read -r idx uuid mem; do
    uuid=$(echo $uuid); mem=$(echo $mem | cut -d' ' -f1)
    if [ "$mem" -lt 1000 ] && ! echo "$busy" | grep -q "$uuid" && ! ls -d $X/E-*/results/logs/gpu$idx.lock >/dev/null 2>&1; then
      if mkdir $LK/gpu$idx.lock 2>/dev/null; then G=$idx; break; fi
    fi
  done < <(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader)
  [ -z "$G" ] && { echo "lane93pg: no empty GPU $(date -Is)"; sleep 300; }
done
trap "rmdir $LK/gpu$G.lock" EXIT
export CUDA_VISIBLE_DEVICES=$G; echo "lane93pg: took GPU $G $(date -Is)"
cd /SSD/actquant_rloop/work/search_tf5; source $E93/code/env.sh; export TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0093/triton15
timeout 900 python -u $E93/code/unit93pg.py $O/unit_gpu.json || { echo "lane93pg: unit FAILED"; exit 2; }
timeout 1800 python -u $E93/code/accept93pg.py --ntest 2 --ntok 200 --M 120 --S 64 --Sa 0,50 --Bs 1,8 --nog 1 --out $O/smoke
python $E93/code/check93pg.py $O/smoke $O/unit_gpu.json --md $O/smoke/smoke.md || { echo "lane93pg: smoke FAILED"; exit 3; }
rc=0
timeout 5400 python -u $E93/code/accept93pg.py --ntest 8 --ntok 1024 --M 400 --S 384 --Sa 0,200 --Bs 1,8,24 --nog 2 --out $O || rc=1
python $E93/code/check93pg.py $O || rc=1; echo "lane93pg: accept rc $rc $(date -Is)"
timeout 2400 python -u $E93/code/bench93pg.py --out $O/bench_pg.json || rc=1; echo "lane93pg: bench pg rc $rc $(date -Is)"
timeout 1800 python -u $E93/code/bench93sw.py --cell sw:w4kv2 --Bs 24 --ctx 16384 --prof 1 --out $O/bench_sw_w4kv2.json || rc=1
timeout 1800 python -u $E93/code/bench93sw.py --cell sw:w4kv4 --Bs 24 --ctx 13376,16384 --prof 1 --out $O/bench_sw_w4kv4.json || rc=1
echo "lane93pg: done rc $rc $(date -Is)"
exit $rc

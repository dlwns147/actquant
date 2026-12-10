#!/bin/bash
# E-0093 step 13 lane (one detached job, one GPU, cap 6 GPU-h): wait for an EMPTY GPU (no compute process and < 1 GiB at two
# checks 300 s apart, mkdir lock shared with the other E-0093 lanes), then
#  1 unit93hq cuda (bit planes, W4 Triton dequant bitwise, qk3 / pv3)                          -> s13/smoke/unit_cuda.json  [gate]
#  2 W4 export of the awqclipstd build (awqexport93.py; rebuild compared bitwise with E-0095's file) -> s13/w4export.json     [gate]
#  3 tiny random model on CUDA, kv3 + kv2p, 64 tokens, B 8 / 24, graph B 8 / 1                  -> s13/smoke/tiny_cuda_*.json [gate]
#  4 smoke on Qwen3.5-4B: kv2p, 64 tokens, B 8, graph B 8                                       -> s13/smoke/acc_kv2p_n64.json [gate]
#  5 acceptance kv4, kv3, kv2p: 1,024 tokens, B 1 / 8 / 24 / 50 eager, graph B 50 / 1           -> s13/acc_<arm>.json
#  6 bench B 50, 32K caps, n 1,024: engine93hq kv4 / kv3 / kv2p x eager / graph; engine93hp kv2p eager; hyb93b + hybrid90
# Step-13 fix (exec_12): GPUS = candidate GPUs (default 7..0); ARMS = arms of steps 5-6 (default kv4 kv3 kv2p); HPB = 1 runs the
# engine93hp / hybrid90 bench; ROLE = main (steps 1-6, writes smoke/lane_gate.{passed,failed}) or arms (waits for the main lane's
# gate marker BEFORE taking a GPU, then runs only steps 5-6 for its ARMS).
E93=/SSD/actquant_rloop/work/rloop/experiments/E-0093; O=$E93/results/s13; LK=$E93/results/logs; J=$E93/jobs.jsonl; RID=${RID:-E-0093-s13lane}
ROLE=${ROLE:-main}; ARMS=${ARMS:-kv4 kv3 kv2p}; HPB=${HPB:-1}
if [ $ROLE = arms ] && [ "${SKIPGATE:-0}" != 1 ]; then
  T0=$(date +%s); fresh() { [ -f $1 ] && [ $(stat -c %Y $1) -ge $T0 ]; }      # markers older than this lane belong to an earlier main lane
  while ! fresh $O/smoke/lane_gate.passed; do fresh $O/smoke/lane_gate.failed && { echo "lane $RID: main lane gate failed"; exit 2; }; sleep 60; done
  echo "lane $RID: main lane gate passed, $(date -Is)"
fi
busy() { nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1)" && return 0
         [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $1)" -ge 1024 ]; }
G=
while [ -z "$G" ]; do
  for g in ${GPUS:-7 6 5 4 3 2 1 0}; do
    busy $g && continue; [ -d $LK/gpu$g.lock ] && continue
    sleep 300; busy $g && continue
    mkdir $LK/gpu$g.lock 2>/dev/null || continue
    G=$g; break
  done
  [ -n "$G" ] || sleep 300
done
trap "rmdir $LK/gpu$G.lock; [ $ROLE = main ] && [ ! -f $O/smoke/lane_gate.passed ] && touch $O/smoke/lane_gate.failed" EXIT
export CUDA_VISIBLE_DEVICES=$G CUBLAS_WORKSPACE_CONFIG=:4096:8; echo "lane $RID: GPU $G free at $(date -Is)"
echo "{\"run_id\": \"$RID\", \"event\": \"gpu\", \"gpu_ids\": [$G], \"where\": \"local:gpu$G\", \"t\": $(date +%s)}" >> $J
source $E93/code/env_hybrid.sh; cd $E93; mkdir -p $O/smoke
export QW=/SSD/huggingface/actquant_E-0095/qweights/q35_4b/w4-awqclipstd W4Q=/SSD/huggingface/actquant_E-0093/w4-awqclipstd-packed.safetensors
export TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0093/triton13
gate() { python -c "import json,sys; d=json.load(open('$1'))['pass']; print('gate $1', d); sys.exit(0 if all(v is not False for v in d.values()) else 2)"; }
if [ $ROLE = main ]; then
rm -f $O/smoke/lane_gate.passed $O/smoke/lane_gate.failed
python -u code/unit93hq.py cuda $O/smoke/unit_cuda.json || { echo "lane: unit FAILED"; exit 2; }
if [ ! -f $W4Q ]; then
  REF=$QW/w4.safetensors    # fixed in exec_12: E-0095's env.sh chain resets QW (to E-0068's path) inside the subshell
  ( source /SSD/actquant_rloop/work/rloop/experiments/E-0095/code/env.sh; cd $E93
    timeout 3600 python -u code/awqexport93.py --bits 4 --group 128 --clip std --model $M4B --outdir /SSD/huggingface/actquant_E-0093/w4-awqclipstd-rebuild \
      --meta $O/w4export_build_meta.json --export $W4Q --export_meta $O/w4export.json --ref $REF ) || { echo "lane: export FAILED"; exit 2; }
fi
nd=$(python -c "import json; print(json.load(open('$O/w4export.json'))['linears_differ_vs_ref'])")
if [ "$nd" != 0 ]; then echo "lane: rebuild differs from E-0095's file in $nd linears: fake side = the rebuild"; export QW=/SSD/huggingface/actquant_E-0093/w4-awqclipstd-rebuild; fi
for arm in kv3 kv2p; do
  timeout 1800 python -u code/accept93hq.py --tiny --arm $arm --n 64 --bs 8,24 --graph_bs 8,1 --out $O/smoke/tiny_cuda_$arm.json || { echo "lane: tiny $arm FAILED (rc)"; exit 2; }
  gate $O/smoke/tiny_cuda_$arm.json || { echo "lane: tiny $arm gate FAILED"; exit 2; }
done
timeout 3600 python -u code/accept93hq.py --arm kv2p --n 64 --bs 8 --graph_bs 8 --out $O/smoke/acc_kv2p_n64.json || { echo "lane: smoke FAILED (rc)"; exit 2; }
gate $O/smoke/acc_kv2p_n64.json || { echo "lane: smoke gate FAILED, stop before the full acceptance"; exit 2; }
echo "lane: smoke passed $(date -Is)"; touch $O/smoke/lane_gate.passed; [ "${SMOKE_ONLY:-0}" = 1 ] && exit 0
else
  nd=$(python -c "import json; print(json.load(open('$O/w4export.json'))['linears_differ_vs_ref'])")
  if [ "$nd" != 0 ]; then export QW=/SSD/huggingface/actquant_E-0093/w4-awqclipstd-rebuild; fi
fi
rc=0
for arm in $ARMS; do
  timeout 5400 python -u code/accept93hq.py --arm $arm --n 1024 --bs 8,24,50 --graph_bs 50,1 --out $O/acc_$arm.json || rc=1; echo "lane93hq: accept $arm rc $rc $(date -Is)"
done
for arm in $ARMS; do for m in eager graph; do
  timeout 2400 python -u code/bench93hq.py --arm $arm --mode $m --n 1024 --out $O/bench_${arm}_$m.json || rc=1; echo "lane93hq: bench $arm $m rc $rc $(date -Is)"
done; done
if [ $HPB = 1 ]; then ( export QW=/SSD/huggingface/actquant_E-0086/qweights/w4-awqonly
  timeout 2400 python -u code/bench93hp.py --arm kv2p --mode eager --n 1024 --out $O/bench_hp_kv2p_eager.json || exit 1
  timeout 2400 python -u code/bench93h.py --n 1024 --out $O/bench93h_n1024.json ) || rc=1; fi
echo "lane93hq: done rc $rc $(date -Is)"; exit $rc

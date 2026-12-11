# he2.sh <model> <tag> [--smoke] : HELMET blocks, every arm at one buffer (Tmax 33280 >= 32768); B = the arm's measured long-input max B (found at the larger buffer, so it fits here).
E99=$PWD; M=$1; TAG=$2; SM=${3:-}
if [ $M = dense ]; then source ../E-0093/code/env.sh; else source ../E-0098/code/env.sh; fi
export TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0099/triton PYTHONPATH=$E99/code:$PYTHONPATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /SSD/actquant_rloop/work/search_tf5
rc=0; ARMS="fp kv4 kv3 kv2"; [ -n "$SM" ] && ARMS=kv3
for ARM in $ARMS; do
  B=$(python3 -c 'import json,sys
b=[x["B"] for x in map(json.loads,open(sys.argv[1])) if x.get("kind")=="max_li"]
print(b[-1])' $E99/results/probes/thr2/${M}_${ARM}_${TAG}.blocks.jsonl) || B=0
  [ -n "$SM" ] && B=2
  if [ "$B" = 0 ]; then echo "ARM $ARM: no max_li record"; rc=1; continue; fi
  python3 -u $E99/code/thr299.py --model $M --arm $ARM --tag $TAG --blocks he_rag,he_rricl,he_qa --B $B --TL 33280 $SM || { echo "ARM $ARM FAILED"; rc=1; }
done
exit $rc

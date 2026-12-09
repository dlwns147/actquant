#!/bin/bash
# nothink.sh <gpu> <arm>...: one lane on one GPU; endpoint 1 (greedy + sample 1K) for each arm in order. After a W2 g128
# arm whose greedy accuracy is < 0.70, the lane builds that method's g32 weights and runs them (prereg fallback).
cd /SSD/actquant_rloop/work/rloop/experiments/E-0076 || exit 1
G=$1; shift
run() { bash code/step.sh E-0076-nothink-$1 $G "python code/gsm76.py --arm $1 --runs nothink:greedy:1024,nothink:sample:1024 --bs_nothink 100 --out results/raw/gsm"; }
mkdir -p results/raw/gsm
for arm in "$@"; do
  run $arm || continue
  if [[ $arm == w2-* && $arm != *-g32 ]]; then
    if python3 - "$arm" <<'E'
import json, sys
r = [json.loads(l) for l in open(f"results/raw/gsm/{sys.argv[1]}_nothink_greedy.jsonl")]
assert len(r) == 300
acc = sum(x["correct"] for x in r) / len(r)
print(sys.argv[1], "nothink greedy", acc, "gate 0.70", "PASS" if acc >= 0.70 else "FAIL -> g32")
sys.exit(0 if acc < 0.70 else 1)
E
    then bash code/quant.sh $arm-g32 $G && run $arm-g32; fi
  fi
done

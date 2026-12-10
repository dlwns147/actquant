#!/bin/bash
# full.sh <MK>...: both arms of each model (awqonly, awqclipstd), nothink greedy 1K + think sampled 16K, items = the first N of E-0076's 300 (N from results/n_per_model.json, 300 unless the pilot cut it), -> results/raw/<MK>/<arm>. Resumable.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0095 || exit 1
rc=0
for K in "$@"; do
  N=$(python3 -c "import json;print(json.load(open('results/n_per_model.json')).get('$K',300))")
  case $K in q35_*) X="--bs 50 --bs_nothink 100";; *) X="--bs 24";; esac
  for A in awqonly awqclipstd; do
    bash code/runm.sh $K $A results/raw/$K/$A nothink:greedy:1024,think:sample:16384 --first $N $X || rc=1
  done
done
exit $rc

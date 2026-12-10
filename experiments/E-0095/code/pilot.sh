#!/bin/bash
# pilot.sh <MK>...: timing pilot = the first 8 items of each cell (both arms, nothink greedy 1K + think 16K sampled), bs 8, -> results/pilot/raw/<MK>/<arm>
cd /SSD/actquant_rloop/work/rloop/experiments/E-0095 || exit 1
rc=0
for K in "$@"; do for A in awqonly awqclipstd; do
  bash code/runm.sh $K $A results/pilot/raw/$K/$A nothink:greedy:1024,think:sample:16384 --first 8 --bs 8 $( [ ${K:0:3} = q35 ] && echo --bs_nothink 8 ) || rc=1
done; done
exit $rc

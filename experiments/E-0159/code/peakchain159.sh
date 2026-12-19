#!/bin/bash
# peakchain159.sh ROW:B:T ... : sequential arena159 runs on the current GPU (CUDA_VISIBLE_DEVICES set by job159.sh); skips finished outputs.
mkdir -p /SSD/actquant_rloop/E-0159/results/peak; cd $TF5
for s in "$@"; do IFS=: read ROW B T <<< "$s"; O=/SSD/actquant_rloop/E-0159/results/peak/${ROW}_B${B}_T${T}.json
  [ -e $O ] && continue
  python /SSD/actquant_rloop/E-0159/e126/arena159.py $ROW $B $T $O > /SSD/actquant_rloop/E-0159/logs/peak_${ROW}_B${B}_T${T}.log 2>&1 || echo "FAILED $s"
done

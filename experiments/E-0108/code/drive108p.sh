#!/bin/bash
# PI 12-13 02:5x: run the remaining E-0108 ZebraLogic / HELMET arms one GPU each on free gs15 GPUs (resume by item id).
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0108; cd $X
SSH="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"
JOBS=()
for a in K K2 S5 K3S5 K2S5; do JOBS+=("E-0108-zb-$a|python \$E108C/run108z.py --arm $a --out \$X108/zebra_prod"); done
for a in S5 K3S5 K2S5; do JOBS+=("E-0108-he16-$a|python \$E108C/run108.py --bench helmet --lens 16k --arm $a --out \$X108/he_prod"); done
for a in A0 R K K2 S5 K3S5 K2S5; do JOBS+=("E-0108-he32-$a|python \$E108C/run108.py --bench helmet --lens 32k --arm $a --out \$X108/he_prod"); done
for j in "${JOBS[@]}"; do
  RID=${j%%|*}; CMD=${j#*|}
  while true; do
    free=$($SSH "nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits" | awk -F', ' '$1!=3 && $2 < 1024 {print $1}' | head -1)
    if [ -n "$free" ]; then out=$(bash code/x108.sh run $RID $free "$CMD" < /dev/null 2>&1); echo "$(date -Is) GPU $free -> $RID: $out" | cut -c1-200; sleep 45; break; fi
    sleep 60
  done
done
echo "all launched $(date -Is)"

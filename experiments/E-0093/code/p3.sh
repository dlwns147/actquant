#!/bin/bash
# E-0093 p3: wait for an EMPTY GPU, then ref-vs-fast hybrid decode runs sequentially on it (1 GPU-h cap: no new run after 50 min).
source /SSD/actquant_rloop/work/rloop/experiments/E-0093/code/env_hybrid.sh
FK=/SSD/actquant_rloop/E-0093/fastkern; O=$E93/results/probes/p3; mkdir -p $O; cd $TF5
while true; do
  for g in 0 1 2 3 4 5 6 7; do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g | tr -d ' ')
    n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $g | wc -l)
    if [ "$u" -lt 1000 ] && [ "$n" = 0 ]; then G=$g; break 2; fi
  done; sleep 300
done
export CUDA_VISIBLE_DEVICES=$G; echo "GPU $G chosen $(date +%s)"; T0=$(date +%s)
run() {  # name path(ref|fast) args...
  n=$1; pth=$2; shift 2
  [ $(( $(date +%s) - T0 )) -gt 3000 ] && { echo "SKIP $n (time cap)"; return; }
  [ -f $O/$n.json ] && return
  if [ $pth = fast ]; then PP="$FK:$PYTHONPATH"; else PP="$PYTHONPATH"; fi
  PYTHONPATH=$PP python -u $E93/code/hyb_p3.py --out $O/$n "$@" 2>&1 | grep -v Warning | tail -3
}
run smoke_ref ref --arm kv2 --B 2 --cap 64; run smoke_fast fast --arm kv2 --B 2 --cap 64
R8=0,1,2,3,4,5,6,7
run kv2_B8_ref ref --arm kv2 --rows $R8; run kv2_B8_fast fast --arm kv2 --rows $R8
run kv2_B1_fast fast --arm kv2 --rows 0; run kv2_B1_ref ref --arm kv2 --rows 0
run kv2_B50_fast fast --arm kv2 --B 50; run kv2_B50_ref ref --arm kv2 --B 50
run fp_B8_fast fast --arm fp --rows $R8; run fp_B8_ref ref --arm fp --rows $R8
echo DONE

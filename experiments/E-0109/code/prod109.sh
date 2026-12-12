#!/bin/bash
# inside aqrl_main on gs15 via job108.sh-style env (env108.sh): bash prod109.sh <G5|G6|G3> <math|zebra|both>
# Plan override: vllm98.Store reads $E67/results/gga_plan.pt, so E67 -> /SSD/actquant_rloop/E-0109/e67_b<b> (symlinked plan). Arm = K3S5 code path, output named K3<G>.
T=$1; W=$2; B=${T#G}; X=/SSD/actquant_rloop/E-0109; export E67=$X/e67_b$B
mkdir -p $E67/results; ln -sf $X/gga_plan_b$B.pt $E67/results/gga_plan.pt
if [ $W != zebra ]; then
  python /SSD/actquant_rloop/work/e98v_code/code/run98v.py --arm K3S5 --name K3$T --sets e90 --cap 16384 --out $X/math > $X/logs/math_K3$T.log 2>&1; echo "rc $? math $T"; fi
if [ $W != math ]; then
  python $E108C/run108z.py --arm K3S5 --out $X/zebra_$T > $X/logs/zebra_K3$T.log 2>&1; echo "rc $? zebra $T"; fi

#!/bin/bash
# E-0073: two detached jobs on gs15 GPUs 4 and 5 (brief). Bucket-outer / option-inner, so a timeout leaves complete
# early buckets for every option. GPU-h bound: timeouts 3.6 h + (2.0 + 1.7) h = 7.3 GPU-h (+ smoke ~0.1) <= 8.
E=/SSD/actquant_rloop/work/rloop/experiments/E-0073
ST=$(for g in 0 1 2 3; do for m in rtn8 pace48 ggapw; do printf "st:$g:$m,"; done; done)
KV=$(for i in 0 1 2 3 4 5 6 7; do for b in 2 4; do printf "kv:$i:$b,"; done; done)
bash $E/code/launch_one.sh E-0073-arms-g4 4 "timeout 3.6h python3 -u \$E73/code/tf73.py --opts gga+pw-rtn,gga+pw-weyl,pace48,rtn8 --out \$E73/results/tf_arms_g4; r=\$?; bash \$E73/code/finalize.sh; exit \$r"
bash $E/code/launch_one.sh E-0073-comp-arms-g5 5 "timeout 2.0h python3 -u \$E73/code/tf73.py --buckets 0,1,2 --opts ${ST}${KV%,} --wopts auto --out \$E73/results/tf_comp; r1=\$?; timeout 1.7h python3 -u \$E73/code/tf73.py --opts gga-rtn,gga-weyl,ef8 --out \$E73/results/tf_arms_g5; r2=\$?; bash \$E73/code/finalize.sh; exit \$((r1 > r2 ? r1 : r2))"

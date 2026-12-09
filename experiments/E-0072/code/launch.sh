#!/bin/bash
# E-0072 full dev run on gs15 GPU 2 only: two detached chains sharing the GPU (each ~40 GiB peak at bs 100).
#  chain-a: calib.py (32 WikiText-2 windows -> results/anchor.pt), then rtn6a, weyl6a, rtn6
#  chain-b: weyl6, rtn7, weyl7 (run id E-0072-chain-b2: chain-b failed rc 1 on the anchor load, fixed in run72.py)
# 100 E-0067 dev ids, cap 8192, bs 100 (one lockstep batch). fp / pace48 / gga+pw-rtn are reused from E-0067 raw/.
cd /SSD/actquant_rloop/work/rloop
C=experiments/E-0072/code; R=/SSD/actquant_rloop/work/rloop/experiments/E-0072/results
r() { echo "python run72.py --arm $1 --model \$M4B --anchor $R/anchor.pt --bs 100 --max_new_tokens 8192 --out $R/raw/$1.jsonl"; }
bash $C/job.sh E-0072-chain-a 2 "cd \$E72/code && python calib.py --model \$M4B --out $R/anchor.pt && $(r rtn6a) && $(r weyl6a) && $(r rtn6)"
bash $C/job.sh E-0072-chain-b2 2 "cd \$E72/code && $(r weyl6) && $(r rtn7) && $(r weyl7)"

#!/bin/bash
# E-0072 smoke (one detached job on GPU 2): production calibration -> results/smoke/anchor.pt, then 2 dev items x
# {rtn6, weyl6a} through the production runner (cap 1024, bs 2) -> results/smoke/raw/.
cd /SSD/actquant_rloop/work/rloop
R=/SSD/actquant_rloop/work/rloop/experiments/E-0072/results/smoke
r() { echo "python run72.py --arm $1 --model \$M4B --anchor $R/anchor.pt --n 2 --bs 2 --max_new_tokens 1024 --out $R/raw/$1.jsonl"; }
bash experiments/E-0072/code/job.sh E-0072-smoke 2 "cd \$E72/code && python calib.py --model \$M4B --out $R/anchor.pt && $(r rtn6) && $(r weyl6a)"

#!/bin/bash
# Phase-A smoke: the 2 smoke items (MATH train, never in the run) through hybrid90.py at cap 2048 (smoke cap; the run uses 32768),
# fp on GPU 0, kv4 on GPU 3, kv3 then kv2 on GPU 7 -> /SSD/actquant_rloop/E-0090/raw_smoke.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0090 || exit 1
S='--smoke --cap 2048 --out /SSD/actquant_rloop/E-0090/raw_smoke'
bash code/job.sh E-0090-smoke-A-fp 0 "python -u \$E90/code/hybrid90.py --arm fp $S"
bash code/job.sh E-0090-smoke-A-kv4 3 "python -u \$E90/code/hybrid90.py --arm kv4 $S"
bash code/job.sh E-0090-smoke-A-kv3kv2 7 "rc=0; for x in kv3 kv2; do python -u \$E90/code/hybrid90.py --arm \$x $S || rc=1; done; (exit \$rc)"

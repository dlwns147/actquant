#!/bin/bash
# E-0085 full run: 6 arms, every endpoint (100 MATH + 50 vt + 50 json_kv, thinking / not), one detached job per GPU (6, 7), arms in sequence.
# Resumable: finished items are skipped. Each arm process is limited to 3 h (timeout), so the run cannot pass 18 GPU-h.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0085
L() { bash code/job.sh E-0085-full-$1 $2 "rc=0; for x in $3; do timeout 10800 python \$E85/code/run85.py --arm \$x --out \$RAW || rc=1; done; flock \$E85/results/.finlock bash \$E85/code/finalize.sh; (exit \$rc)"; }
L g6 6 "fp16 w4kv3 knap5.155"
L g7 7 "w4kv4 w4kv2 grid5.155"

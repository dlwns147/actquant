#!/bin/bash
# E-0091 smoke: 2 items per task (1 per input length for RULER / BABILong; 2 at 16K bin for html) x every arm, smoke item files,
# raw -> $RAW_SMOKE. Co-located with E-0090 (one process per GPU, memory capped): GPU 0 dense fp16/w4kv4/w4kv2, GPU 7 dense knap/grid, GPU 3 hybrid.
cd /SSD/actquant_rloop/work/rloop/experiments/E-0091 || exit 1
O=/SSD/actquant_rloop/E-0091/raw_smoke
D() { echo "rc=0; for x in $1; do timeout 1800 python -u \$E91/code/run91.py --arm \$x --out $O --smoke --mem_gib 36 || rc=1; done; (exit \$rc)"; }
bash code/job.sh E-0091-smoke-dense-g0 0 dense "$(D 'fp16 w4kv4 w4kv2')"
bash code/job.sh E-0091-smoke-dense-g7 7 dense "$(D 'knap5.155 grid5.155')"
bash code/job.sh E-0091-smoke-hybrid-g3 3 hybrid "rc=0; for x in fp kv4 kv2; do timeout 1800 python -u \$E91/code/hybrid91.py --arm \$x --out $O --smoke --bs 2 --mem_gib 20 || rc=1; done; (exit \$rc)"

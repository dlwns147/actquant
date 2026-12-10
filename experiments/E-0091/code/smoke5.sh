#!/bin/bash
# E-0091 rev 5 smoke: the r5_smoke items (2 html_2k items with prompts in [14000, 16000) and 2 countdown_0.5k items; never in a cell) x every
# arm, decode cap 768 (smoke only), raw -> /SSD/actquant_rloop/E-0091/raw5_smoke.  GPU $1: dense 5 arms; GPU $2: hybrid 3 arms (may be the same GPU: memory caps 48 + 40 GiB).
cd /SSD/actquant_rloop/work/rloop/experiments/E-0091 || exit 1
O=/SSD/actquant_rloop/E-0091/raw5_smoke
bash code/job.sh E-0091-r5-smoke-g$1 $1 dense "rc=0; for x in fp16 w4kv4 w4kv2 knap5.155 grid5.155; do timeout 1200 python -u \$E91/code/run5d.py --arm \$x --out $O --sel smoke --cap_override 768 --mem_gib 48 || rc=1; done; (exit \$rc)"
bash code/job.sh E-0091-r5-smoke-h-g$2 $2 hybrid "rc=0; for x in fp kv4 kv2; do timeout 1200 python -u \$E91/code/run5h.py --arm \$x --out $O --sel smoke --cap_override 768 --bs_a 2 --bs_b 2 --mem_gib 40 || rc=1; done; (exit \$rc)"

#!/bin/bash
# Phase-B smoke: each pick (results/smoke/picks/<arm>.json = results/picks/<arm>.json; prog s scaled to 1024 so the switch happens inside the
# 2048-token smoke cap) on the 2 smoke items, cap 2048, -> /SSD/actquant_rloop/E-0090/raw_smoke (next to the phase-A smoke rows).
cd /SSD/actquant_rloop/work/rloop/experiments/E-0090 || exit 1
S='--smoke --cap 2048 --out /SSD/actquant_rloop/E-0090/raw_smoke'
lane() { local C='rc=0'; for x in "${@:3}"; do C="$C; python -u \$E90/code/hybrid90.py --arm $x --spec \$E90/results/smoke/picks/$x.json $S || rc=1"; done; bash code/job.sh $1 $2 "$C; (exit \$rc)"; }
lane E-0090-smoke-B-g0 0 sens3 mix3 prog3
lane E-0090-smoke-B-g3 3 knap3 sens25 mix25
lane E-0090-smoke-B-g7 7 prog25 knap25

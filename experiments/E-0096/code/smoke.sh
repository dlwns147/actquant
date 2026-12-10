#!/bin/bash
# smoke.sh <gpu> <arm...>: per arm 4 items (cap 64), B=1 vs B=4, rows -> $RAW96/smoke; the comparison is code/smoke_cmp.py
rc=0; for arm in "$@"; do for b in 1 4; do timeout 1200 python -u $E96/code/run96.py --arm $arm --out /SSD/actquant_rloop/E-0096/smoke --sel smoke --nitems 4 --cap 64 --B $b --tag _B$b || rc=1; done; done; (exit $rc)

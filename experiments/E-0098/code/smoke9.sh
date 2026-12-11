#!/bin/bash
# exec_9 smoke: A2, A5, S2, S3 (real pairings) 2 items, cap 256, packed98; then A3 same. Output /SSD/actquant_rloop/E-0098/x9/smoke.
R=/SSD/actquant_rloop/work/rloop/experiments/E-0098/results; O=/SSD/actquant_rloop/E-0098/x9/smoke
for r in A2 A5 A3 S2_GGA_PW S3_GGA44; do
  python -u $E98C/packed98.py --row $r --rows-json $R/freeze_s2/rows.json,$R/freeze_s3/rows.json --out $O --sel smoke --nitems 2 --cap 256 --B 2 || echo "SMOKE_FAIL $r"
done
python -u $E98C/packed98.py --row S4_HybridQuant --rows-json $R/freeze_s4/rows.json --out $O --sel smoke --nitems 2 --cap 256 --B 2 || echo "SMOKE_FAIL S4"

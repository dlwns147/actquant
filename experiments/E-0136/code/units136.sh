#!/bin/bash
# E-0136 unit-cost shard: units136.sh <gpu> <shard 0..2>; skips cells already done is NOT supported, so a restart redoes the shard.
G=$1; S=$2; cd /SSD/actquant_rloop/E-0136
B="python -u code/strided136.py --traces p6/traces118p6.json --sub sub40.json"; W4=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16
bash code/job136.sh p1-units$S $G "$B --teacher-file cells/teacher40.pt --model $W4 --cellfile code/cells_units_$S.txt --out cells/units"

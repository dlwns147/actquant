#!/bin/bash
# E-0136 p1 GPU chain (inside aqrl_main, cwd /SSD/actquant_rloop/E-0136): teacher -> plans -> units. usage: chain136.sh <gpu>
G=$1; cd /SSD/actquant_rloop/E-0136
B="python -u code/strided136.py --traces p6/traces118p6.json --sub sub40.json"
ORIG=/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B; W4=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16
[ -e cells/teacher40.pt ] || bash code/job136.sh p1-teacher $G "$B --teacher-out cells/teacher40.pt --model $ORIG --out cells/teacher"
[ -e cells/plans/FLOOR_s128.json ] || bash code/job136.sh p1-plans $G "$B --teacher-file cells/teacher40.pt --model $W4 --cellfile code/cells_plans.txt --out cells/plans"
[ -e cells/units/u95_16_s128.json ] || bash code/job136.sh p1-units $G "$B --teacher-file cells/teacher40.pt --model $W4 --cellfile code/cells_units.txt --out cells/units"

#!/bin/bash
# k274.sh SPEC.. = k235.sh with 70 slots (stage A, one text x 70 rows) or as many as the spec has rows (step 274)
C=$(cd "$(dirname "$0")" && pwd)
for j in "$@"; do n=$(python3 -c "import json,sys;print(json.load(open('/SSD/actquant_rloop/e185/assets/E-0191/specs/$j.json'))['mf'])") || exit 2; RF_SLOTS=$n bash $C/k235.sh $j || exit 1; done

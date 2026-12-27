#!/bin/bash
# exact gate first (unless on file), then the 8-bit laws and gate texts; stops at a FAIL
[ -f /SSD/actquant_rloop/E-0194/q9/exact/verdict.json ] || bash /SSD/actquant_rloop/work/rloop/experiments/E-0194/code/q9_gpu.sh exact || exit 1
python3 -c "import json,sys;sys.exit(0 if json.load(open('/SSD/actquant_rloop/E-0194/q9/exact/verdict.json'))['PASS'] else 7)" || { echo "exact gate FAIL: stop"; exit 7; }
for a in "8" "8 none"; do bash /SSD/actquant_rloop/work/rloop/experiments/E-0194/code/q9_gpu.sh law $a || exit 1; done
bash /SSD/actquant_rloop/work/rloop/experiments/E-0194/code/q9_gpu.sh gate8 A2F && bash /SSD/actquant_rloop/work/rloop/experiments/E-0194/code/q9_gpu.sh gate8 none

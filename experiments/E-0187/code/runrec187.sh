#!/bin/bash
# runrec187.sh SPEC_TAG ROWS : one recorder job (rec187.py = br187 + input recorder) in the container cwd /SSD/actquant_rloop/E-0187 (env187.sh sourced);
# ROWS = arms recorded (val: R0,EX; cal / ho: R0). Outputs out/rec/SPEC_TAG.jsonl (+ heads.npz R0 stats, + .rec_<rid>.pt records), log logs/rec_SPEC_TAG.log.
TAG=$1; ROWS=${2:-R0}; mkdir -p out/rec logs
MFX=$(python3 -c "import json;print(len(json.load(open('specs/$TAG.json'))['rows']))")
export E168_PLAN=/SSD/actquant_rloop/E-0183/plans/HX1017.pt E93_MF=$MFX E187R_ROWS=$ROWS E187R_SNAPH=/SSD/actquant_rloop/E-0187/results/heads187r.json
python -u code/rec187.py --spec specs/$TAG.json --out out/rec/$TAG.jsonl --no-graph > logs/rec_$TAG.log 2>&1

#!/bin/bash
# run193.sh SPEC ARM...  cwd any, inside the container (sjobcmd191.sh)
set -u; cd /SSD/actquant_rloop/E-0193; [ "$E170_DM" = 1 ] || exit 2; C=/SSD/actquant_rloop/work/rloop/experiments/E-0193/code; SP=$1; shift
export E168_PLAN=/SSD/actquant_rloop/E-0183/plans/HX1017.pt E190_LAM=32 TRITON_CACHE_DIR=/tmp/triton_193 E93_MF=$(python3 -c "import json;print(len(json.load(open('specs/$SP.json'))['rows']))")
for A in "$@"; do case $A in
  BULK) U='[12544,12544,12544,12544,12544,12544,12544,12544]';;
  FWD) U='[12544,13056,13568,14080,14720,15488,16256,17152]';;
  BWD) U='[17152,16256,15488,14720,14080,13568,13056,12544]';;
  SMK) U='[768,768,1024,1024,1152,1152,1280,1280]';;
  *) exit 2;; esac
  E193_UNTIL=$U python -u $C/brk193.py --spec specs/$SP.json --out out/${SP}_$A.jsonl > logs/${SP}_$A.log 2>&1 || { tail -n 20 logs/${SP}_$A.log | cut -c1-600; exit 1; }
  grep -a "brk193\|need\|done {" logs/${SP}_$A.log | cut -c1-400; echo "$A ok"; done

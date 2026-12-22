#!/bin/bash
# run187ex.sh TAG...: exact-state free generation (br185 snapshot, graph mode) of specs/TAG.json in turn, inside sjobcmd187.sh. Outputs out/ex/TAG.jsonl.
cd /SSD/actquant_rloop/E-0187; mkdir -p out/ex logs; source code/env187.sh
for t in "$@"; do
  export E93_MF=$(python3 -c "import json;print(len(json.load(open('specs/$t.json'))['rows']))") TRITON_CACHE_DIR=/tmp/triton_ex_$t
  python -u code/br185.py --spec specs/$t.json --out out/ex/$t.jsonl > logs/$t.log 2>&1 || exit $?
done

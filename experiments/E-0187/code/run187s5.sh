#!/bin/bash
# run187s5.sh TAG...: step-5 free generation (br185 snapshot, graph mode); TAG = <A8|P2|PW>_<00..07|smoke>. Outputs out/s5/TAG.jsonl.
cd /SSD/actquant_rloop/E-0187; mkdir -p out/s5 logs
for t in "$@"; do
  export E168_PLAN=/SSD/actquant_rloop/E-0187/plans/${t%%_*}.pt; source code/env187.sh
  export E93_MF=$(python3 -c "import json;print(len(json.load(open('specs/$t.json'))['rows']))") TRITON_CACHE_DIR=/tmp/triton_s5_$t
  python -u code/br185.py --spec specs/$t.json --out out/s5/$t.jsonl > logs/s5_$t.log 2>&1 || exit $?
done

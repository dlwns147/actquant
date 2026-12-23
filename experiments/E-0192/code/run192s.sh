#!/bin/bash
# run192s.sh ktest | ARM...: forced read of step 18's texts at W5S widths with one part of the weak update compensated. ub, uc: E-0191 code (whole decay change | entering write); ud, ue: E-0192 code (scalar decay | erasure along the key)
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments; O=$C/E-0191/calls; cd $A/E-0191; [ "$E170_DM" = 1 ] || exit 2
export E190_LAM=32 E168_PLAN=$A/E-0190/plans/W5S.pt; P0=${PYTHONPATH:-}
for x in "$@"; do case $x in ktest|ud|ue) S=$C/E-0192/code; export TRITON_CACHE_DIR=/tmp/triton_192s;; ub|uc) S=$C/E-0191/code; export TRITON_CACHE_DIR=/tmp/triton_191c;; *) exit 3;; esac
  export PYTHONPATH=$S:$C/E-0190/code:$C/E-0191/code:$P0
  if [ $x = ktest ]; then python -u $S/cmp191.py ktest 2>&1 | tail -6; [ ${PIPESTATUS[0]} = 0 ] || exit 1; continue; fi
  if [ $x = free ]; then :; fi; L=$O/joblogs/pc_W5S_$x.log; E191_CMP=W5S_$x E93_MF=$(python3 -c "import json; print(len(json.load(open('specs/px_W5S.json'))['rows']))") python -u $S/cmp191.py --spec specs/px_W5S.json --out $O/px_out/pc_W5S_$x.jsonl > $L 2>&1 || { tail -n 20 $L | cut -c1-500; exit 1; }
  grep "cmp191\]" $L | cut -c1-300; echo "$x ok"; done

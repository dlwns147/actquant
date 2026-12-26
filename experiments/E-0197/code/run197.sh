#!/bin/bash
# in the container: run197.sh cpu | s197 | PF_00 .. | f_ARM_i e35_ARM_i | gradeARM   (settings = E-0194 run115c.sh: HX1017, HX1017_u2; own specs, outputs and logs)
set -u; A=/SSD/actquant_rloop; X=$A/work/rloop/experiments; C=$X/E-0197/code; W=$A/E-0197; mkdir -p $W/out/results $W/logs
cd $X/E-0098 && source code/env.sh; cd $A/E-0187 && source code/env187.sh; cd $W; nvidia-smi -L; [ "${E170_DM:-}" = 1 ] || exit 2
export E190_LAM=32 E190_EPS=0.2 PYTHONPATH=$X/E-0191/code:$X/E-0190/code:${PYTHONPATH:-} E168_PLAN=$A/E-0183/plans/HX1017.pt E191_CMP=HX1017_u2 TRITON_CACHE_DIR=/tmp/triton_197 PYTHONDONTWRITEBYTECODE=1
run() { local j=$1; shift; [ -s out/$j.jsonl.info.json ] && [ -s out/$j.jsonl.j107.npz ] && { echo "$j there"; return 0; }; export E93_MF=$(python3 -c "import json;print(len(json.load(open('specs/$j.json'))['rows']))")
 python -u $C/joint197.py --spec specs/$j.json --out out/$j.jsonl "$@" > logs/$j.log 2>&1 && { grep "^\[j107\]\|br185\] done" logs/$j.log | cut -c1-700; echo "$j ok"; } || { grep "^\[j107\]" logs/$j.log | tail -n 6 | cut -c1-900; tail -n 20 logs/$j.log | cut -c1-600; echo "$j FAIL"; return 1; }; }
rc=0; for j in "$@"; do case $j in
 cpu) python3 $C/joint197.py cpu115c || exit 1;;
 s197) J115_CHK=1 run s197 --stat-from 100000 && python3 $C/mk197.py prefix && J115_CHK=1 run s197f --stat-from 100000 && python3 $C/mk197.py scheck && python3 $C/mk197.py same && echo "s197 SMOKE PASS" || { echo "s197 SMOKE FAIL"; exit 1; };;
 grade*) python3 $C/mk197.py check ${j#grade} && python3 $C/grade197.py ${j#grade} || exit 1;;
 f_*|e35_*) run $j --stat-from 256 || rc=1;;
 PF_00) J115_CHK=1 run $j || rc=1;;      # every row checked: here the 3-bit prefix is longer than the prompt
 *) run $j || rc=1;; esac; done; [ $rc = 0 ] && echo "JOB DONE"; exit $rc

#!/bin/bash
# gs14b.sh GPU SCRIPT SPEC... (= gs14x.sh for benchmark specs bARM_kk / e35_ARM_cN; brings back E-0194/b/NAME.jsonl*, NAME = SPEC without a leading b): run code/SCRIPT SPEC one after another on one gs14 GPU (container aqrl_e187, ours); E-0191/out/f/PREFIX_JOB.jsonl* and the log come back after each. Code and specs must be there (tar over ssh)
G=$1; X=$2; shift 2; F=/login2-data/leesangjun/.ssh/origin.conf; S="ssh -n -F $F gs02-gs14"; R=/SSD/actquant_rloop/e185/assets; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop; rc=0
for j in "$@"; do n=${j#b}
 $S "docker exec aqrl_e187 bash -c 'cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd /SSD/actquant_rloop/E-0187 && source code/env187.sh; export CUDA_VISIBLE_DEVICES=$G PYTHONDONTWRITEBYTECODE=1; bash /SSD/actquant_rloop/work/rloop/experiments/E-0194/code/$X $j'"; r=$?
 $S "cd $R && tar cf - E-0191/logs/$j.log \$(ls E-0194/b/$n.jsonl* 2>/dev/null)" | tar xf - -C $D --skip-old-files; [ $r = 0 ] || rc=1; echo "part $j rc $r"; sleep 3; done; exit $rc

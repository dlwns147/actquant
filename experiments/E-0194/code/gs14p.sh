#!/bin/bash
case "${2:-}" in *\ *) exec bash "$(dirname "$0")/gs14pair.sh" "$@";; esac   # 12-31: runs r4156 to r4167 were queued under this name with "SCRIPT SPEC" groups; new ones call gs14pair.sh
# gs14p.sh GPU SCRIPT PREFIX JOB... (= gs14x.sh, brings back E-0191/out/f/PREFIX_JOB.npz instead of .jsonl; no busy check, lab.py --on owns the card): run code/SCRIPT JOB one after another on one gs14 GPU (container aqrl_e187, ours); refuses a busy GPU; E-0191/out/f/PREFIX_JOB.jsonl* and the log come back after each. Code and specs must be there (tar over ssh)
G=$1; X=$2; P=$3; shift 3; F=/login2-data/leesangjun/.ssh/origin.conf; S="ssh -n -F $F gs02-gs14"; R=/SSD/actquant_rloop/e185/assets; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop; rc=0
for j in "$@"; do n=$P$j
 $S "docker exec aqrl_e187 bash -c 'cd /SSD/actquant_rloop/work/rloop/experiments/E-0098 && source code/env.sh && cd /SSD/actquant_rloop/E-0187 && source code/env187.sh; export CUDA_VISIBLE_DEVICES=$G PYTHONDONTWRITEBYTECODE=1; bash /SSD/actquant_rloop/work/rloop/experiments/E-0194/code/$X $j'"; r=$?
 $S "cd $R && tar cf - E-0191/logs/f_$n.log \$(ls E-0191/out/f/$n.npz 2>/dev/null)" | tar xf - -C $D --skip-old-files; [ $r = 0 ] || rc=1; echo "part $j rc $r"; sleep 3; done; exit $rc

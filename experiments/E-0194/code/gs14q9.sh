#!/bin/bash
# gs14q9.sh GPU SCRIPT STAGE..: kjob_9b.sh's command (run9b.sh or run9br.sh) on one gs14 card in container aqrl_q9 (gs14q9_setup.sh); afterwards every file not on /data-store1 yet comes back (files that exist there are never replaced)
G=$1; X=$2; shift 2; F=/login2-data/leesangjun/.ssh/origin.conf; S="ssh -n -F $F gs02-gs14"; R=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/q9root; W=/SSD/actquant_rloop; T=$(date +%s)
$S "docker exec aqrl_q9 bash -c 'export E168_PLAN=$W/E-0183/plans/HX1017.pt PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=$G; cd $W/work/rloop/experiments/E-0098 && source code/env.sh && cd $W/E-0191 && source $W/E-0187/code/env187.sh && export TRITON_CACHE_DIR=/tmp/triton_$T.$G && bash $W/work/rloop/experiments/E-0194/code/$X $*'"; r=$?
$S "cd /dev/shm/aqrl_q9/root && find E-0191 E-0194 -type f -newermt @$T ! -name '*.part' ! -name '*.tmp*' -print0 | tar cf - --null -T -" | tar xf - -C $R --skip-old-files || r=1; echo "gs14q9 $X $* rc $r"; exit $r

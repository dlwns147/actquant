#!/bin/bash
# force133.sh ARM (host, step 133 / 134): when an arm's natural parts are all in: end / force / check specs in a CPU job, then the forced runs, on gs14 (a card free or in line). MK=mk133.py RUN=run133.sh NOTE by environment
set -u; a=$1; cd /login2-data/leesangjun/SJ/actquant/rloop; C=experiments/E-0194/code; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop; F=/login2-data/leesangjun/.ssh/origin.conf; MK=${MK:-mk133.py}; RUN=${RUN:-run133.sh}
timeout 400 srun -p cpu-max10 -q nogpu -c 4 --mem=24G bash $D/E-0190/logs/dev/run.sh "cd /SSD/actquant_rloop/work/rloop/$C; python -u $MK end $a && python -u $MK force $a && python -u $MK check $a" 2>&1 | grep -v "slurm\|srun\|GSAI"
S=$(cd $D/E-0191/specs; ls e35_d13$a.json d113_${a}_*.json 2>/dev/null | sed 's/.json//'); n=$(echo "$S" | grep -c d113_); [ $n -ge 1 ] || { echo "no forced specs"; exit 1; }
(cd $D && tar cf - $(for s in $S; do echo E-0191/specs/$s.json; done)) | ssh -F $F gs02-gs14 "tar xf - -C /SSD/actquant_rloop/e185/assets" || exit 1
E=$(echo "$S" | grep e35); for s in $(echo "$S" | grep d113_); do X=; [ $s = d113_${a}_0 ] && X=$E
 python3 scripts/lab.py run E-0194 --gpus 1 --hours 0.4 --on gs14 --note "$NOTE arm $a: $X $s (ended inside thinking / enforced end)" -- env bash $C/gs14b.sh '{gpu}' $RUN $X $s 2>&1 | tail -1 | cut -c1-120; done

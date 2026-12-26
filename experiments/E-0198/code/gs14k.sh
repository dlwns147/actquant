#!/bin/bash
# gs14k.sh GPU bd40[ab]K_KK : one part of arm K on a gs14 card (L40S, container aqrl_e187; pattern of E-0194/code/gs14b.sh). Its Slurm twin aqrl_e198_K[ab]_KK is withdrawn when this one starts; if the twin runs or is done, nothing runs here
G=$1; j=$2; n=${j#b}; P=/login2-data/leesangjun/SJ/actquant/rloop/experiments; F=/login2-data/leesangjun/.ssh/origin.conf; H=gs02-gs14; S="ssh -n -F $F $H"; R=/SSD/actquant_rloop; T=$R/e185/assets; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop
X=E-0198/code/run140h.sh
case $j in bd40[ab]K_[0-9][0-9]) k=${j#bd40}; tw=aqrl_e198_K${k:0:1}_${k#*_};; bd40bP_0[4-7]) tw=aqrl_e198_Pb_${j#*_}; X=E-0194/code/run140.sh;; e35_d40*) tw=none_$j; n=$j;; *) exit 2;; esac
[ -f $D/E-0194/b/$n.jsonl.info.json ] && { echo "$j is on file already, nothing run"; exit 0; }
q=$(squeue -h -u $USER -n $tw -o "%i %T") || { echo "squeue failed"; exit 4; }
case "$q" in *RUNNING*|*COMPLETING*|*CONFIGURING*) echo "the Slurm twin $q has it, nothing run"; exit 0;; esac
c="joint140h.py mk140h.py run140h.sh"
tar cf - -C $P/E-0198/code $c | ssh -F $F $H "docker exec -i aqrl_e187 bash -c 'd=$R/work/rloop/experiments/E-0198/code; t=\$(mktemp -d \$d/.k.XXXX); tar xf - -C \$t && mv -f \$t/* \$d/ && rmdir \$t'" || exit 5
tar cf - -C $D E-0191/specs/$j.json | ssh -F $F $H "tar xf - -C $T" || exit 5
m="cat E-0198/code/joint140h.py E-0198/code/mk140h.py E-0198/code/run140h.sh E-0194/code/joint138.py E-0194/code/mk140.py E-0194/code/run140.sh E-0195/code/kvarn.py E-0195/code/drv3.py | md5sum"
a=$(cd $P && eval "$m"); b=$($S "docker exec aqrl_e187 bash -c 'cd $R/work/rloop/experiments && $m'"); [ "$a" = "$b" ] || { echo "code on gs14 differs from here"; exit 6; }
for i in $(echo "$q" | awk '$2=="PENDING"{print $1}'); do scancel $i && echo "Slurm twin $i withdrawn"; done; sleep 5
squeue -h -u $USER -n $tw -o "%i %T" | grep -q RUNNING && { echo "the twin started meanwhile, nothing run"; exit 0; }
$S "docker exec aqrl_e187 bash -c 'cd $R/work/rloop/experiments/E-0098 && source code/env.sh && cd $R/E-0187 && source code/env187.sh; export CUDA_VISIBLE_DEVICES=$G PYTHONDONTWRITEBYTECODE=1; bash $R/work/rloop/experiments/$X $j'"; r=$?
$S "cd $T && tar cf - E-0191/logs/$j.log \$(ls E-0194/b/$n.jsonl* 2>/dev/null)" | tar xf - -C $D --skip-old-files || r=7; echo "part $j rc $r"; exit $r

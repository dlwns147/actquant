#!/bin/bash
# next91.sh ARM GPU (login node): step 91, after an arm's 8 chunks: end-rule specs; if none is needed, grade + deadline specs + launch on gs14:GPU. With end-rule texts: launch those first, then run again with E35=done
set -u; cd /login2-data/leesangjun/SJ/actquant/rloop; a=$1; g=$2; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop; F=/login2-data/leesangjun/.ssh/origin.conf; C=experiments/E-0194/code; X=/SSD/actquant_rloop/work/rloop/experiments/E-0194/code
push(){ (cd $D && tar cf - "$@") | ssh -F $F gs02-gs14 "tar xf - -C /SSD/actquant_rloop/e185/assets"; }
go(){ python3 scripts/lab.py run E-0194 --gpus 1 --hours $1 --on gs14:$g --note "step 91: ${*:2}" -- bash $C/gs14b.sh $g run194b91.sh ${@:2} 2>&1 | grep "started\|refus" | cut -c1-80; }
if [ "${E35:-}" != done ]; then python3 $C/mk91e.py $a; if [ -e $D/E-0191/specs/e35_$a.json ]; then push E-0191/specs/e35_$a.json; go 0.3 e35_$a; exit; fi; fi
timeout 118 srun -p cpu-max10 -q nogpu -c 4 --mem=24G bash $D/E-0190/logs/dev/run.sh "python -u $X/score91.py grade $a && python -u $X/mk91d.py $a" 2>&1 | grep "forced\|Error\|texts" | cut -c1-200
S=$(cd $D/E-0191/specs; ls d91_${a}_*.json | sed 's/.json//' | tr '\n' ' '); push $(for s in $S; do echo E-0191/specs/$s.json; done); go 0.8 $S

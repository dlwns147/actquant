#!/bin/bash
# chain62.sh: as each thinking chunk of the candidate ends, make its switch spec and submit its answers; when all is there, score62.py once -> D/E-0194/step62.txt
cd /login2-data/leesangjun/SJ/actquant/rloop; X=experiments/E-0194; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop; B=$D/E-0194/b; K="00 01 02 03 04 05 06 m0 m1 m2 m3"
for i in $(seq 1 1400); do new=0; for k in $K; do [ -f $B/bfz_F1u_$k.jsonl.info.json ] && [ ! -f $D/E-0191/specs/ansW_bfz_F1u_$k.json ] && { sleep 6; python3 $X/code/mk194sw2.py bfz_F1u $k; new=1; }; done
 [ $new = 1 ] && timeout 300 bash $X/submit.sh 2>&1 | grep started | cut -c1-60
 n=0; for k in $K; do [ -f $B/ansW_bfz_F1u_$k.jsonl.info.json ] && n=$((n+1)); done; [ $n = 11 ] && [ -f $B/bfzE_HX.jsonl.info.json ] && [ -f $B/bfzE_HC.jsonl.info.json ] && break; sleep 10; done; sleep 10
[ $n = 11 ] || { echo "gave up, $n of 11"; exit 1; }
srun -p cpu-max10 -q nogpu -c 8 --mem=32G bash $D/E-0190/logs/dev/run.sh "python -u /SSD/actquant_rloop/work/rloop/experiments/E-0194/code/score62.py > /SSD/actquant_rloop/E-0194/step62.txt 2>&1"; cat $D/E-0194/step62.txt

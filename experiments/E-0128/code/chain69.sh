#!/bin/bash
# E-0128 p69 chain (login node, detached): grid done -> group cells -> pull + analysis -> DP plans -> accuracy launch. log: results/p69/chain.log
cd /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0128 || exit 1
S="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"; R=/SSD/actquant_rloop/E-0128; export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
log() { echo "[chain69 $(date +%s)] $*"; }
waitn() { # waitn <pattern> <count> : wait until that many done markers
  for i in $(seq 1 600); do n=$($S "docker exec aqrl_main bash -c 'ls $R/p69/A432/done | grep -c \"$1\"'" 2>/dev/null); [ "${n:-0}" -ge $2 ] && return 0; sleep 60; done; return 1; }
log start; waitn '^f64_L[0-9]*$' 24 || { log "grid wait timeout"; exit 2; }; log "grid done"
for pair in "0 6" "1 12" "2 18"; do set -- $pair
  $S "docker exec -d aqrl_main bash -c 'cd $R && CUDA_VISIBLE_DEVICES=$1 nohup bash code69/p69f.sh p69/A432/shardsf/GL$2.txt GL$2 64 > logs/p69f_GL$2.log 2>&1'"; done
waitn '^f64_GL' 3 || { log "group wait timeout"; exit 2; }; log "group cells done"
mkdir -p results/p69/cellsf64; $S "docker exec aqrl_main tar -C $R/p69/A432/cellsf64 -cf - ." | tar -C results/p69/cellsf64 -xf -; log "pulled $(ls results/p69/cellsf64 | grep -c json) json"
python3 code/ana_p69g.py results/p69/cellsf64 results/p69 > results/p69/ana.log 2>&1 || { log "ana failed"; exit 3; }; log "analysis done"
python3 code/mkp69dp.py results/p69/costs69.npz results/p69/dp > results/p69/dp.log 2>&1 || { log "dp failed"; exit 4; }; log "dp done"
tar -cf - -C results/p69/dp bits_H7.npy bits_H9p09.npy bits_HG7.npy bits_HG9p09.npy | ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15 "docker exec -i aqrl_main bash -c 'mkdir -p $R/p69/conv && tar -C $R/p69/conv -xf -'"
B() { python3 -c "import json;print(json.load(open('results/p69/dp/check69.json'))['$1']['bytes'])"; }
P=$R/p69/conv
$S "docker exec aqrl_main bash -c 'cd $R; python3 p12/conv_p12.py p69/conv | tail -4; cat >> p52/accjobs.txt <<EOT
P69H7|J|K3 H7 $P/plan_H7.pt $(B H7) -|6,7,8,9
P69H9|J|K3 H9p09 $P/plan_H9p09.pt $(B H9p09) -|6,7,8,9
P69H7s10|J|K3 H7 $P/plan_H7.pt $(B H7) -|10,11,12,13
P69H9s10|J|K3 H9p09 $P/plan_H9p09.pt $(B H9p09) -|10,11,12,13
P69HG7|J|K3 HG7 $P/plan_HG7.pt $(B HG7) -|6,7,8,9
P69HG9|J|K3 HG9p09 $P/plan_HG9p09.pt $(B HG9p09) -|6,7,8,9
P69HG7s10|J|K3 HG7 $P/plan_HG7.pt $(B HG7) -|10,11,12,13
P69HG9s10|J|K3 HG9p09 $P/plan_HG9p09.pt $(B HG9p09) -|10,11,12,13
EOT
tail -8 p52/accjobs.txt'"
for pair in "0 P69H7 P69HG7s10" "1 P69H9 P69HG9s10" "2 P69H7s10" "4 P69H9s10" "5 P69HG7" "7 P69HG9"; do set -- $pair; G=$1; shift
  $S "docker exec aqrl_main bash -c 'cd $R; mkdir -p logs; nohup setsid bash code/p52acc.sh $G $* > logs/E-0128-p69acc-gpu$G.log 2>&1 < /dev/null & echo launched gpu $G $*'"; done
echo "{\"run_id\": \"E-0128-p69acc\", \"event\": \"started\", \"t\": $(date +%s), \"eta_min\": 200, \"why\": \"p69 accuracy 8 runs (P69H/HG 7,9 x seeds 6-9,10-13) gpus 0,1,2,4,5,7 (0 and 1 chain a 2nd run)\"}" >> jobs.jsonl
log "accuracy launched; chain end"

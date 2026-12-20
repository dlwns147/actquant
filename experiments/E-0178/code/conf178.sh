#!/bin/bash
# conf178.sh (12-20 21:0x, PI): B2 won the PoC (+7.0 [2.0, 12.0] on 200 MATH, 1 seed) -> confirmation: HX1017 vs B2, quad, cap 16384,
# 730 MATH (E-0169 dev 930 minus the 200 PoC items) + 546 ZebraLogic (ZEBRA_MANIFEST169), seeds 162001 + 162002; workers on free gs15 GPUs 0-7.
R=/SSD/actquant_rloop/E-0178; P=$R/conf; mkdir -p $P/out; cd $R
log() { echo "$(date -Is) $*" >> logs/conf178.log; }
source /SSD/actquant_rloop/E-0173/code/env170_quad.sh
python3 - <<'PY'
import json
Q='/SSD/actquant_rloop/E-0169/p4/queue'; poc={i['id'] for i in json.load(open('/SSD/actquant_rloop/E-0178/poc/math200.json'))}
it=[i for i in json.load(open(f'{Q}/MATH_b0.json'))+json.load(open(f'{Q}/MATH_b1.json')) if i['id'] not in poc]
json.dump(it,open('/SSD/actquant_rloop/E-0178/conf/math730.json','w')); print(len(it))
PY
M=$P/math730.json; Z=/SSD/actquant_rloop/E-0169/p3/items_final/ZEBRA_MANIFEST169.json; HX=/SSD/actquant_rloop/E-0169/p4/PLANS/HX1017.pt; B2=$R/alloc/B2.pt
: > $P/queue.txt
for task in math zebra; do IT=$M; [ $task = zebra ] && IT=$Z; for s in 1 2; do for arm in hx b2; do PL=$HX; [ $arm = b2 ] && PL=$B2
  echo "${arm}_${task}_s$s quad $PL $task 16200$s $IT $P/out" >> $P/queue.txt; done; done; done
N=$(grep -c . $P/queue.txt); log "conf launch: $N lines"
for g in 0 1 2 3 4 5 6 7; do setsid bash code/qconf178.sh $g > logs/conf_worker_g$g.log 2>&1 < /dev/null & done
while [ "$(grep -c 'E-0178-conf-.*"event": "end"' jobs_remote.jsonl)" -lt "$N" ]; do [ -e $P/STOP ] && exit 0; sleep 60; done
python3 /SSD/actquant_rloop/E-0177/code/score177.py $P/out $P/scored.jsonl >> logs/conf178.log 2>&1 && python3 code/cmpconf178.py $P/scored.jsonl >> logs/conf178.log 2>&1
log "conf done"

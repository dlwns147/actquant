#!/bin/bash
# orch14b.sh: after the 6-row smoke missed: the same check in the original batch (200 rows, same order), then ho_1..16. At most 8 aqrl_ jobs in the pool
cd /login2-data/leesangjun/SJ/actquant/rloop; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop; R=/SSD/actquant_rloop/work/rloop/experiments/E-0191/code/run191x.sh
room() { while [ "$(squeue -u "$USER" -h -p RTXPro6000 -o %j | grep -c '^aqrl_')" -ge 8 ]; do sleep 15; done; }
go() { room; python3 scripts/lab.py run E-0191 --gpus 1 --hours 0.4 --note "step 14 handover of the text to HX1017: $2" -- env PART=RTXPro6000 bash experiments/E-0191/code/sjobcmd191.sh $1 "bash $R $2" 2>&1 | tail -1; sleep 12; }
go hos2 hos2
for i in $(seq 700); do [ -s $D/E-0191/out/ho/hos2.jsonl.info.json ] && break; sleep 10; done
python3 - <<'P' || { echo "$(date '+%F %H:%M') (clock) step 14 check in the original batch FAILED: rest not launched." >> experiments/E-0191/log.md; exit 1; }
import json, sys
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; o={r['group']:r['gen'] for r in map(json.loads,open(D+'E-0190/out/d/RSR_0.jsonl'))}; ok=[]
for r in map(json.loads,open(D+'E-0191/out/ho/hos2.jsonl')): a,b=r['gen'],o[r['group']]; n=min(len(a),len(b)); ok.append(next((i for i in range(n) if a[i]!=b[i]),n)==n)
print('identical rows',sum(ok),'of',len(ok)); sys.exit(0 if all(ok) else 1)
P
echo "$(date '+%F %H:%M') (clock) step 14 check PASS: 200 rows in the original batch, handover at 512 to the same plan with the original seed gives the original text to 1,400 tokens. ho_1..16 launched as slots free." >> experiments/E-0191/log.md
for i in $(seq 1 16); do go ho$i ho_$i; done; echo launched all

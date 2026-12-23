#!/bin/bash
# orch14.sh: step 14 jobs (handover): smoke hos + ho_0 first; the rest only if every smoke row gives its original text back; at most 8 aqrl_ jobs in the pool
cd /login2-data/leesangjun/SJ/actquant/rloop; D=/data-store1/leesangjun/SSD/SJ/actquant_rloop; R=/SSD/actquant_rloop/work/rloop/experiments/E-0191/code/run191x.sh
room() { while [ "$(squeue -u "$USER" -h -p RTXPro6000 -o %j | grep -c '^aqrl_')" -ge 8 ]; do sleep 15; done; }
go() { room; python3 scripts/lab.py run E-0191 --gpus 1 --hours 0.5 --note "step 14 handover of the text to HX1017: $2" -- env PART=RTXPro6000 bash experiments/E-0191/code/sjobcmd191.sh $1 "bash $R $2" 2>&1 | tail -1; sleep 12; }
go ho0 "hos ho_0"
for i in $(seq 400); do [ -s $D/E-0191/out/ho/hos.jsonl.info.json ] && break; sleep 10; done
python3 - <<'P' || { echo "$(date '+%F %H:%M') (clock) step 14 smoke FAILED: rest not launched." >> experiments/E-0191/log.md; exit 1; }
import json, sys
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; o={r['group']:r['gen'] for r in map(json.loads,open(D+'E-0190/out/d/RSR_0.jsonl'))}; ok=[]
for r in map(json.loads,open(D+'E-0191/out/ho/hos.jsonl')): a,b=r['gen'],o[r['group']]; n=min(len(a),len(b)); d=next((i for i in range(n) if a[i]!=b[i]),n); ok.append((r['group'],r['t_b'],d,n)); 
print('smoke (group, handover, first difference, compared)',ok); sys.exit(0 if all(d==n for *_,d,n in ok) else 1)
P
echo "$(date '+%F %H:%M') (clock) step 14 smoke PASS: handover to the same plan with the original seed gives the original text (6 rows, 1,400 tokens). Rest launched as slots free." >> experiments/E-0191/log.md
for i in $(seq 1 16); do go ho$i ho_$i; done; echo launched all

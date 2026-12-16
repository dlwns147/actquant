#!/bin/bash
# E-0128 p29 setup (gs15 aqrl_main): p29/addr (6 plans + runs.json), p29/accjobs.txt (gen jobs on p26_math30, seeds 0,1)
cd /SSD/actquant_rloop/E-0128 || exit 1; mkdir -p p29/addr logs
for t in J72 JW72 D82 DW82; do cp -n p26/addrB/kv_$t.json p26/addrB/plan_$t.pt p29/addr/; done
for t in DG82 JG72; do cp -n p27/kv_$t.json p27/plan_$t.pt p29/addr/; done
python3 - <<'PY'
import json
B = dict(J72=9161568, JW72=9158752, D82=9084000, DW82=9078880, DG82=9078880, JG72=9156704)
json.dump({t: dict(kvplan=f'kv_{t}.json', state=f'B29{t}', s32=f'plan_{t}.pt', state_bytes=b, f2=0, f3=0, idx=t, cost=None, L_used=None, ledger_ok=True) for t, b in B.items()}, open('p29/addr/runs.json', 'w'))
PY
R=/SSD/actquant_rloop/E-0128
: > p29/accjobs.txt
for t in DG82 DW82; do echo "G29_$t|M|$R/p29/addr/kv_$t.json B29$t $R/p29/addr/plan_$t.pt $( [ $t = DG82 ] && echo 9078880 || echo 9078880 )|0,1" >> p29/accjobs.txt; done
sed -e 's#p26/accjobs.txt#p29/accjobs.txt#; s#acc26#acc29#g; s#claims26#claims29#g; s#logs26#logs29#g; s#jobs26_gs15#jobs29_gs15#g; s#p26acc#p29acc#g; s#triton128p26a#triton128p29a#g; s#p26_math240#p26_math30#' code/p26acc.sh > code/p29acc.sh
ls p29/addr; cat p29/accjobs.txt; grep -n "acc29\|math30\|accjobs" code/p29acc.sh | head

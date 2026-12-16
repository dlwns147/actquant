#!/bin/bash
# E-0128 p37 setup (gs15 aqrl_main): p37/addr with K3 KV + DG82 / DW82 / D82 state plans.
cd /SSD/actquant_rloop/E-0128 || exit 1; mkdir -p p37/addr logs
cp -n p32/addr/kv_DG82.json p32/addr/plan_DG82.pt p32/addr/plan_P82_K3u0.pt p37/addr/; cp -n p33/addr/plan_DW82.pt p37/addr/
python3 - <<'PY'
import json
d = json.load(open('p37/addr/kv_DG82.json'))['W']; assert all(x == 3 for l in d for h in l for x in h), 'kv not K3 uniform'
R = {}
for t, f, b in (('DG82', 'plan_DG82.pt', 9078880), ('DW82', 'plan_DW82.pt', 9078880), ('D82', 'plan_P82_K3u0.pt', 9084000)):
    R[t] = dict(kvplan='kv_DG82.json', state='B37' + t, s32=f, state_bytes=b, f2=0, f3=0, idx=t, cost=None, L_used=None, ledger_ok=True)
json.dump(R, open('p37/addr/runs.json', 'w')); print(list(R))
PY

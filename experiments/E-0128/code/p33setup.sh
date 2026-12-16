#!/bin/bash
# E-0128 p33 setup (gs15 aqrl_main): p33/addr with 3 new cells: A_K3FP (K3 KIVI g128 KV + fp32 state), B_DG82S (bf16-like KV W=16 + DG82 state), C_DW82S (W=16 KV + DW82 state)
cd /SSD/actquant_rloop/E-0128 || exit 1; mkdir -p p33/addr logs
cp -n p29/addr/kv_DG82.json p29/addr/plan_DG82.pt p29/addr/plan_DW82.pt p33/addr/
python3 - <<'PY'
import json
json.dump(dict(W=[[[16, 16] for _ in range(4)] for _ in range(8)], avg=16.0, note='p33 KV width 16 (qmax 65535, = p9 U_base)'), open('p33/addr/kv_W16.json', 'w'))
R = {'A_K3FP': dict(kvplan='kv_DG82.json', state='fp32', s32=None, state_bytes=None, f2=0, f3=0, idx='A_K3FP', cost=None, L_used=None, ledger_ok=True)}
for t in ('DG82', 'DW82'):
    R['B_' + t if t == 'DG82' else 'C_' + t] = dict(kvplan='kv_W16.json', state='B33' + t, s32=f'plan_{t}.pt', state_bytes=9078880, f2=0, f3=0, idx=t, cost=None, L_used=None, ledger_ok=True)
json.dump(R, open('p33/addr/runs.json', 'w'))
d = json.load(open('p33/addr/kv_DG82.json'))['W']; assert all(x == 3 for l in d for h in l for x in h), 'kv_DG82 not K3 uniform'
print(list(R))
PY

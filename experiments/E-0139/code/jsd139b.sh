#!/bin/bash
# E-0139 p2 paired JSD: whole-model plan = E-0138 A plan (plan_P138A.pt), layer 21 unchanged (BASE, BASE2 = repeat noise control) or one two-head width swap
# (X1: h22 2->4, h28 4->2; X2: h1 3->4, h29 4->3). p76 harness unchanged: fp32, K3 KV, fp32 teacher, c24 traces[:4] whole, 128-token chunks, every position scored.
source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd /SSD/actquant_rloop/E-0128 || exit 1
M=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16; X=/SSD/actquant_rloop/E-0139/jsd_p2; mkdir -p $X/plans
export TRITON_CACHE_DIR=/tmp/triton139j_$$ P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee PYTHONPATH=/SSD/actquant_rloop/E-0128/code76:/SSD/actquant_rloop/E-0128/code72:/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH E125_SYNC=1 P76_SUB=1; unset P68_NOKV
python - $X/plans <<'P' || exit 1
import sys, torch
a = torch.load('/SSD/actquant_rloop/E-0138/conv/plan_P138A.pt', weights_only=False, map_location='cpu')
for tag, sw in (('BASE', []), ('BASE2', []), ('X1', [(22, 2, 4), (28, 4, 2)]), ('X2', [(1, 3, 4), (29, 4, 3)])):
    d = dict(a); d['plan'] = {k: (v[0].clone(), v[1]) for k, v in a['plan'].items()}; bits = d['plan'][sorted(d['plan'])[21]][0]
    for h, x, y in sw: assert int(bits[h]) == x, (h, int(bits[h])); bits[h] = y
    torch.save(d, f'{sys.argv[1]}/{tag}.pt')
P
U=p76/urun_e139j_$$; python3 code72/p72mk.py $U BASE=$X/plans/BASE.pt=6998368 BASE2=$X/plans/BASE2.pt=6998368 X1=$X/plans/X1.pt=6998368 X2=$X/plans/X2.pt=6998368 || exit 1
python -u code76/strided128_p76.py --traces p76/c24_traces.json --items p76/c24_items.json --model $M --strides 128 --util 0.80 --kvtok 500000 --n 4 --keep \
  --teacher-file p76/teacher_c24.pt --out $X/cells --cells PLAN=$U=BASE:1000,PLAN=$U=BASE2:1000,PLAN=$U=X1:1000,PLAN=$U=X2:1000
rc=$?; rm -rf $U /tmp/triton139j_$$; exit $rc

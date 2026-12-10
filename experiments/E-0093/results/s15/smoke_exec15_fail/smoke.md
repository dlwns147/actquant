# E-0093 step 15 smoke (accept93pg on /SSD/actquant_rloop/work/rloop/experiments/E-0093/results/s15/smoke)

params: p 1792, L 200, S 64, Sa 0,50, M 120, ntok 200, prompts [70, 86]

| check | expected | actual | tolerance | pass |
|---|---|---|---|---|
| unit: _attn_pg vs sp3 kernel (arena strides, phase gate), GPU | pass | True | bitwise | True |
| known answer: pg with s >= L vs engine93sw, w4kv4, forced, B 1 | bitwise all steps | [(0, True, None), (1, True, None), (1, True, None)] | bitwise | True |
| (a) stored KV2 vs fake requant + later KV2, s = 0 | max |diff| 0 | {'k_maxabs': None, 'v_maxabs': 0.0, 'k_exact_min': None, 'v_exact_min': 1.0, 'k_req': None, 'v_req': None, 'k_after': None, 'v_after': 1.0, 'switched': 2} | 0 (exact) | False |
| (a) stored KV2 vs fake requant + later KV2, s = 50 | max |diff| 0 | {'k_maxabs': None, 'v_maxabs': 0.0, 'k_exact_min': None, 'v_exact_min': 1.0, 'k_req': None, 'v_req': None, 'k_after': None, 'v_after': 1.0, 'switched': 2} | 0 (exact) | False |
| (b) B1_vs_B8 | bitwise | [(0, 0), (1, 0)] | bitwise | True |
| (b) B1_graph_vs_B1_nograph | bitwise | [(0, 0)] | bitwise | True |
| NaN steps in packed logits (B 1) | 0 | 0 | 0 | True |

gaps (test, pre-switch max/median, post-switch max/median, argmax agree pre / post): [[0, [0.5703125, 0.3046875], [2.09375, 0.375], 1.0, 1.0], [1, [0.5625, 0.3125], [2.86328125, 0.5], 1.0, 1.0]]
switches per B: {"1": 2, "8": 2}
OVERALL: FAIL

# E-0093 step 15 smoke (accept93pg on /SSD/actquant_rloop/work/rloop/experiments/E-0093/results/s15/smoke)

params: p 1792, L 260, S 100, Sa 0,100, M 240, ntok 260, prompts [348, 929]

| check | expected | actual | tolerance | pass |
|---|---|---|---|---|
| unit: _attn_pg vs sp3 kernel (arena strides, phase gate), GPU | pass | True | bitwise | True |
| known answer: pg with s >= L vs engine93sw, w4kv4, forced, B 1 | bitwise all steps | [(3, True, None), (4, True, None), (4, True, None)] | bitwise | True |
| (a) stored KV2 vs fake requant + later KV2, s = 0 | max |diff| 0 | {'k_maxabs': 0.0, 'v_maxabs': 0.0, 'k_exact_min': 1.0, 'v_exact_min': 1.0, 'k_req': 1.0, 'v_req': 1.0, 'k_after': 1.0, 'v_after': 1.0, 'switched': 2} | 0 (exact) | True |
| (a) stored KV2 vs fake requant + later KV2, s = 100 | max |diff| 0 | {'k_maxabs': 0.0, 'v_maxabs': 0.0, 'k_exact_min': 1.0, 'v_exact_min': 1.0, 'k_req': 1.0, 'v_req': 1.0, 'k_after': 1.0, 'v_after': 1.0, 'switched': 2} | 0 (exact) | True |
| (b) B1_vs_B8 | bitwise | [(3, 0), (4, 0)] | bitwise | True |
| (b) B1_graph_vs_B1_nograph | bitwise | [(3, 0)] | bitwise | True |
| NaN steps in packed logits (B 1) | 0 | 0 | 0 | True |

gaps (test, pre-switch max/median, post-switch max/median, argmax agree pre / post): [[3, [2.25, 0.375], [16.03125, 1.125], 0.9900990099009901, 1.0], [4, [1.9375, 0.3125], [5.8125, 1.03125], 0.9900990099009901, 0.9748427672955975]]
switches per B: {"1": 2, "8": 2}
OVERALL: PASS

## exec_16 notes (step 15 fix)
- Cause of the exec_15 FAIL (kept in `results/s15/smoke_exec15_fail/`): coverage of the check, not the engine. SINK = 8, kg = 128, so fk = 128 and K positions [0, 128) are the bf16 sink; the first quantized K group is [128, 256). The exec_15 smoke prompts (70 / 86 tokens, M 120, so N = 190 / 206) never completed it: ke = 128 = fk, and every K field was None.
- Fix: `accept93pg.py --tests` selects prompts. The smoke uses tests 3 and 4 (348 and 929 tokens), with M 240, s ∈ {0, 100}, S 100, ntok 260. `check93pg.py` now fails if any of k / v re-quantized / after-switch coverage is None. The engine is unchanged.
- Coverage (layer 0 and 35 shown in `pg_storage_per.json`, all 36 layers checked):

| test | n | s | switch at | K re-quantized | K after switch | K max abs | V max abs |
|---|---|---|---|---|---|---|---|
| 3 | 348 | 0 | 348 | [128, 256) (prefill) | [256, 384), [384, 512) | 0 | 0 |
| 3 | 348 | 100 | 448 | [128, 384) (prefill) | [384, 512) | 0 | 0 |
| 4 | 929 | 0 | 929 | [128, 896) (prefill) | [896, 1152) | 0 | 0 |
| 4 | 929 | 100 | 1029 | [128, 896) (prefill), [896, 1024) (decode, at KV4) | [1024, 1152) | 0 | 0 |

- Known-answer contrast: (k) pg with s >= L (never switches) vs engine93sw w4kv4. Predicted difference: 0, bitwise at every step. Observed: bitwise on 3 / 3 runs. Registered direction of the switch effect: packed-vs-fake logit gaps are no smaller after the switch than before. Observed max / median: test 3 went from 2.25 / 0.375 to 16.03 / 1.125, test 4 from 1.94 / 0.31 to 5.81 / 1.03. Argmax agreement after the switch: 1.00 and 0.975.
- Code hash (code/ without `__pycache__`): 8a73b13ccc61ddf28e171a738aa485a3d55e7c1d64e6fcd49a0bbe196229c9d6. Run E-0093-s15smoke2, GPU 6, 195 s, rc 0.

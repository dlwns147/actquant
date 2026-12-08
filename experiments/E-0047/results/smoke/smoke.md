# E-0047 smoke

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum` in experiments/E-0047): `3b7a81f7ea8ac707e5001a0afc7a1e604d93059987c355aa4e8d4bb7d4ad4b37`
Library (search_tf5/model/hybrid): hybridq.py `d08fe4db…`, __init__.py `1970c88a…`. Run: E-0047-smoke3 (gs15 GPU 0, tf5 image, sdpa).

## Sanity tests (E-0047-partA2, E-0047-diag; results/partA/)
| test | expected | actual | tolerance |
|---|---|---|---|
| RTN quantizer: max abs error / (scale/2), bits 2/4/8 | <= 1 | 0.99999 / 0.99999 / 1.00003 | 1e-4 (fp32 rounding) |
| RTN 16 bits = identity | True | True | exact |
| FP parity, HybridQ (all 16 bit) vs stock, identical calls, 8 prompts, Qwen3.5-4B / Nemotron-3-Nano-4B | max abs dlogit <= 1e-3 | 0.0 / 0.0 | 1e-3 |
| one-shot forward vs prefill + token-by-token (stock), fp32 weights, Qwen3.5-4B | <= 1e-3 | 2.4e-4 (top-1 1.000) | 1e-3 |
| same, bf16 (as run) | bf16 noise | max 3.34 at one position; tail NLL 2.0646 / 2.0738; top-1 0.992 | — |
| token-by-token decode repeated in one process | 0 | 0.0 | exact |
| KIVI fake quant actually applied (2-bit, G=R=32, 1K tokens) | keys change, done = 992 tokens per attention layer | rel. change 0.27, 8 layers x 992 | — |
| same prompt id in two processes (FP arm, 2 prompts) | identical | margins 6.875/6.875, 6.6875/6.6875, NLL equal, same text | exact |

## Through the production scorer (results/smoke: 2 Qwen prompts 4K+16K, sel 2 prompts, restore 1, Nemotron 1 prompt, C-0146 1 x 512-token segment + 2 prompts)
`python scripts/score.py experiments/E-0047 --results results/smoke` (full output: score_smoke.json):
```
verdict kill, problems [], lock_ok True
win  wrong_record_rate_state4 0.0    not met  n 1
win  alloc_disagreement_4bit  0.862  met      n 1
kill wrong_record_rate_state4 0.0    met      n 1
kill alloc_disagreement_4bit  0.862  not met  n 1
```
Every win / kill row shows a value; no problems. (Smoke values are not results.)
Earlier smokes: smoke_v1 (control-set matching left an unmeasured set; per_unit unit ids not unique), smoke_v2
(prompt keys depended on PYTHONHASHSEED: same prompt id differed across processes) — both fixed before smoke3 (their folders were deleted).

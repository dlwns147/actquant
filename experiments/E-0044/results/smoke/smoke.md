# E-0044 smoke — revision 6 (gs15, RTXPro6000, transformers-5 stack search_tf5, fake-quant KIVI + ThinK path)

The revision 1-5 smoke on the old stack (L40S, Slurm) is archived in `results/smoke_tf4_L40S/` (its smoke.md, score
outputs) and its FP16 head identification in `results/heads_tf4_L40S/`. Rev 6 re-runs both on tf5 (run E-0044-smoke5,
`code/smoke.sh`): `results/heads/` (FP16 heads + sanity, tf5) and `results/smoke/` (1 allocation, <= 2 eligible events).
The gate below is written by `code/gate.py` when the smoke ends (started by `code/drive.sh`).

## Sanity test (prereg Sanity line)
| check | expected | tolerance | actual |
|---|---|---|---|
| FP16 model (no compression), 20 fresh prompts (alloc 0 items 0-19): divergence events | 0 | exact | see gate section |
| r0 replay reproduces the generated token at the divergent step | >= 99% of events | >= 0.99 | see gate section (smoke events; full-panel value in metrics.json) |

## exec_4 (2026-12-09) pre-GPU checks, tf5 image on gs15 (CPU only)
- test_parser.py: PARSER_OK (correct / splice / near_miss / wrong_record / malformed fixtures).
- transformers 5.26.0; model.tf5 ATTN = sdpa451; Qwen3 k_norm layout as on 4.x; RestoreCache → TF5KIVIFakeCache → KIVIFakeCache.
- memory ≤ cap for all 10 allocations.
- Code hash at the end of exec_4: 74c23fad218a7f85c17f2aa9718869e54bac5aac7e07a799c91851de7f36722e
- GPU smoke E-0044-smoke5: not yet run. It is queued by the helper E-0044/drive2, because no gs15 GPU was free.

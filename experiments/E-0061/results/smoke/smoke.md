# E-0061 smoke / sanity, prereg r2 (exec_3, 2026-12-09)

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`, inside experiments/E-0061, at launch):
24c5c467f3de1ced46abd0648a9d3029325e364fed100953146dfe7bc9e86abf (includes code/__pycache__/*.pyc, which python rewrites);
without __pycache__: 77098dfe6564201d6e6be48f884c4b127c980b1301a17c3b0cd93ce8ece599e1 (= code_rev 77098dfe6564201d of the
r2 full-run lines in jobs.jsonl). The smoke ran on exactly this code; nothing was edited between smoke and launch.
r1 smoke (gates quantized, code cc439855...) moved to results/discarded_r1/smoke/.

## r2 code changes since r1
- code/awqgptq61.py: KEEP_BF16 = GDN in_proj_a / in_proj_b: no Hessian, no AWQ scale, no GPTQ; AWQ group for GDN layers
  is input_layernorm -> {in_proj_qkv, in_proj_z}; 150 quantized linears per width (r1: 186).
- code/e61.py: KEEP_BF16 excluded from linear_names -> WeightSets never swaps the gates (AWQ+GPTQ and RTN reference sets
  alike) and byte_model counts them in the BF16 remainder (n_lin 1,371,537,408 vs r1 1,372,717,056; the 1,179,648 gate
  parameters = 18 GDN layers x 2 x 16 x 2048 moved to n_other). WeightSets(lazy=True) holds one quantized set at a time.
- code/ppl61.py: lazy weight sets, cells ordered by weight set, cross-entropy in 256-row slices (r1's E-0061-lookup-ppl
  died of CUDA OOM in F.cross_entropy while sharing GPU 5 with the 75 GB GSM8K job). Values unchanged: the BF16 smoke PPL
  9.7494 / 8.0803 equals r1's exactly.
- code/launch.sh: run ids -r2; code/finalize.sh: r2 run ids, deletes the r1 weights after a successful finalize.
- new: code/smoke61.sh (this smoke), code/compare_r1r2.py (reconstruction error r1 vs r2).

## Sanity test (registered)
Unchanged from exec_2 (results/sanity/): the W16/KV16/BF16 cell uses no quantized weights, so r2 does not touch it.
| check | expected | actual | tolerance | pass |
|---|---|---|---|---|
| W16/KV16/BF16 MK-NIAH 16K, E-0059 seed 59101, 100 items | 1.00 | 1.00 | 3 pp | yes |
| W16/KV16/BF16 lookup 8K, E-0059 seed 59001, 100 items | 0.99 | 0.99 | 3 pp | yes |
| W16/KV16/S8EF GSM8K 200 vs E-0054 0.290 | in Wilson 95% [0.231, 0.357] | pending (full-run cell w16_kv16_s8ef, job E-0061-gsm-a-r2) | binomial | pending |

## Smoke through the production scorer (results/smoke/, `bash code/smoke61.sh 2 5`)
2 items per task (MK-NIAH 16K seed 61101, lookup 8K seed 61001, GSM8K 2 problems at bs 2, PPL windows 0-1) x 3 cells
(w16_kv16_bf16, w4_kv4_s8ef, w2_kv2_s8ef); weight sets loaded from the r2 files (sha of first 16 MB: awqgptq4
818c8182220e9cbe, awqgptq2 a651854ad2681c1c; r1 were 1825ee96..., ade73abb...). All 5 steps rc 0.
- MK-NIAH: bf16 2/2 (margins 11.75 / 10.12), W4/KV4 2/2 (10.62 / 8.25), W2/KV2 0/2 malformed ('1913, 1914, and 1920, 1920, ...',
  '1000000000...'; margins -1.75 / -3.06).
- lookup: bf16 2/2 (11.0 / 11.88), W4/KV4 2/2 (9.0 / 10.44), W2/KV2 0/2 malformed (' a high value of the value of the value ...',
  ' 10000 is the value of the value ...'; margins -6.56 / -3.63).
- GSM8K: 0/2 in all 3 cells; bf16 1 wrong_number (answer 3, gold 540) + 1 cap, W4/KV4 2 cap, W2/KV2 2 cap (repeat ratio 0.45).
- PPL: bf16 9.7494 / 8.0803; W4/KV4 10.1481 / 8.3990 (r1 10.1481 / 8.4020); W2/KV2 161.70 / 167.38 (r1 150.6 / 158.0).
- per_unit.jsonl / metrics.json / tables.md / outputs.jsonl / bytes.json written by finalize61.py (rc 0).

`python scripts/score.py experiments/E-0061 --results results/smoke` (results/smoke/score_out.txt): verdict "none",
problems ["no ```predictions block with rows in prereg.md"] (engineering prereg: no win / kill rows), lock_ok true,
prereg sha256 72d8934b...7349 (r2), source results/smoke/per_unit.jsonl.

## Known-answer contrast
- Real smoke rows, PPL loss (mean window NLL cell - BF16, the registered paired loss): by hand w4_kv4_s8ef +0.0394,
  w2_kv2_s8ef +2.9197; finalize61 gives +0.039 [+0.039, +0.040] and +2.920 [+2.809, +3.031]: same sign and size.
- MK-NIAH / lookup w2_kv2 0/2 vs bf16 2/2 -> registered difference -1.000 (finalize: -1.000), w4_kv4 2/2 -> 0.000.
- (exec_2 synthetic check on the unchanged finalize61.py: 10/100 flips -> -0.100 [-0.16, -0.05].)

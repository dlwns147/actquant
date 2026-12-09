# E-0061 smoke / sanity (exec_2, 2026-12-09)

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`, inside experiments/E-0061): cc439855fb5d04406b322430b2c4b44ed4f04798616afb019bc47d4c9e478ef4
(the runners e61.py / run61.py / gsm61.py / ppl61.py / common59.py are byte-identical to the ones the smoke ran; finalize61.py
was written before it built the smoke per_unit; launch.sh / finalize.sh are wrappers added after the smoke.)

## Sanity test (registered)
| check | expected | actual | tolerance | pass |
|---|---|---|---|---|
| W16/KV16/BF16 MK-NIAH 16K on E-0059 seed 59101, 100 items | 1.00 (E-0059 bf16) | 1.00 (100/100) | 3 pp | yes |
| W16/KV16/BF16 lookup 8K on E-0059 seed 59001, 100 items | 0.99 (E-0059 bf16) | 0.99 (99/100, 1 wrong_record) | 3 pp | yes |
| W16/KV16/S8EF GSM8K 200 vs E-0054 2B S8EF 0.290 | inside Wilson 95% of 58/200 = [0.231, 0.357] | pending: this is grid cell w16_kv16_s8ef, run first in job E-0061-gsm-a; finalize writes metrics.json sanity_full | binomial interval | pending |
| (extra) BF16 chunked 32K PPL, 8 windows vs E-0054 single-pass 9.549 | ~9.549 | pending (cell w16_kv16_bf16 of E-0061-lookup-ppl; 2-window smoke: 9.749 / 8.080) | report | pending |
Rows: results/sanity/rows_mkniah16k.jsonl, rows_lookup8k.jsonl (logs mk.log / lk.log).

## Unit checks (results/sanity/unit.json, code/sanity61.py): pass = True
- masked KIVI quantizer == fq_asym when all valid: True; pad-aware groups exact: True
- Sess61 KIVI == search_tf5 HybridQ.quant_kv (E-0058 config, G=R=32), bits 4/3/2, snapshot and +3 steps: {"4": [true, true], "3": [true, true], "2": [true, true]}
- S8EF state == HybridQuant store arithmetic Q(S+r), snapshot and +3 steps: True, True (18 GDN layers, snapshot rel. err 0.0124, state dtype torch.float32)
- BF16-state / KV16 session leaves logits bit-identical: True
- weight relative error (Frobenius, all decoder linears): {"awqgptq3": 0.2775, "rtn3": 0.2269, "rtn2": 0.5323} (AWQ+GPTQ minimises output error, so its weight error is larger than RTN's at 3 bits; output errors per linear are in results/qweights/w*_meta.json)

## Smoke through the production scorer (results/smoke/)
2 items per task (MK-NIAH 16K seed 61101, lookup 8K seed 61001, GSM8K problems 1-2 of the subset at bs 2, PPL windows 0-1)
in 3 cells: w16_kv16_bf16, w4_kv4_s8ef, w2_kv2_s8ef. per_unit.jsonl / metrics.json / tables.md written by code/finalize61.py.
- MK-NIAH: bf16 2/2, W4/KV4 2/2 (margins 11.75/10.12 vs 10.12/7.5), W2/KV2 0/2 malformed ('2005. The sp', '100000000000').
- lookup: bf16 2/2, W4/KV4 2/2, W2/KV2 0/2 malformed (' a. The valu').
- GSM8K: 0/2 in all 3 cells; 5 of 6 hit the 4096 cap (E-0054 2B S8EF: 174/200 hit the cap); W2/KV2 text is digit noise.
- PPL (2 windows): bf16 9.749 / 8.080; W4/KV4 10.148 / 8.402; W2/KV2 150.6 / 158.0.
- timing: GSM8K 27 ms/step at bs 2, 133 ms/step at bs 200 (256-step probe, w4_kv2_s8ef) -> ~9-10 min per cell for 4096 steps.

`python scripts/score.py experiments/E-0061 --results results/smoke`:
verdict "none", problems ["no ```predictions block with rows in prereg.md"] (engineering prereg: no win / kill rows exist,
so no row can show a value); lock_ok true, prereg sha256 6717b888...8f94, source results/smoke/per_unit.jsonl.

## Known-answer contrast
1. Synthetic: 100 MK-NIAH units, ref all correct, w4_kv4_s8ef wrong on 10 -> registered difference (cell - BF16 ref,
   paired) must be -0.100. finalize61 gives -0.100, bootstrap 95% [-0.16, -0.05], n_paired 100.
2. Real smoke rows: PPL loss of w2_kv2_s8ef = mean window NLL difference by hand 2.8551 -> finalize61 +2.855 [+2.737, +2.973];
   MK-NIAH w2_kv2 (0/2) vs bf16 (2/2) -> -1.000 as expected.

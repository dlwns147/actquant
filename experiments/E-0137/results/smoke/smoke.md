# E-0137 smoke (call exec_2, 12-16; code hash b89f7f092ba6d8d39485a250f9c0e1f7d5dd0b852870ed18165e4fc5a6e1786a)
All steps below ran on this code (smoke.sh gpu, smoke.sh check, ref_compare.py). GPUs gs15 0 (arena), 1 / 2 (reference rows), 5 / 7 (production smoke rows), each at 0 MiB before launch, released after. ~0.1 GPU-h.

## Smoke (production rows, issue 6: bin labels corrected)
2 items x seed 0 x {D93, G93}, cap 1024: **algebra|1013 = 2-4K** (n_in 89) and **precalculus|631 = 12-16K** (n_in 102) (frozen A0 bins in e137_smoke2.json; the exec_1 text had these reversed). Both arms EXIT 0; all 4 rows hit the 1024 cap (value 0, expected at this cap); analyzer + finalize path ran on them (results/smoke/per_unit.jsonl, verdict_record.json; diff 0, verdict 'defeat' = upper bound ≤ 0 on a degenerate all-zero sample, not informative).

## Arena / gating peak (issue 1; results/smoke/arena.json, arena_{K3D93,K3G93,K}.json)
Packed engine (E-0126 engine98y, K3 g128 KV via arms126 rows K3D93 / K3G93 / K), one 2,048-token request each (n_in 51 + forced 1,997 generated, stops disabled), RTX PRO 6000, sdpa:
| arm | plan loaded by the engine (E126_SPLAN) | sha256 | resident state | state bytes/row (store slice) | arena bytes @2,048 | KV bytes/token |
|---|---|---|---|---|---|---|
| D93 | /SSD/actquant_rloop/E-0128/p12/plans/plan_K3D93.pt | 1f55d24c6f0ad7ab…dd7b (= file on disk) | packed GGA codes uint8 + fp16 aux + PW queue (FP8 uint8 + fp32 scales); 20 width-32 heads kept fp32 in aux | 20,004,096 (arg 20,004,192) | 45,759,888 | 6,656 |
| G93 | /SSD/actquant_rloop/E-0136/plans/plan_G20.pt | 8bfdfe8bc9d7b293…9364 (= file on disk) | same codec; no width-32 heads | 19,998,208 (arg 19,998,304) | 45,754,000 | 6,656 |
| K3 (fp32 state, KIVI K3) | none | – | fp32 recurrent state in HF cache | 0 (fp32 recurrent state 50,331,648 B per row counted in the arena) | 73,924,752 | 6,656 |
Arena per row = slice allocation delta of one slice (/MF 32: KV arena codes + rings + state codes/aux/PW queues, 42,024,336 B for D) + decode scratch SS/SO (2,162,688 B) + conv state (1,572,864 B; bf16 x len 4 x 24 GDN layers, from conv1d weight shape; allocated at join, analytic) (+ fp32 recurrent state for K3). Persistent buffers per row for D (bytes): KV ak 6,815,744 / av 6,815,744 / ring wk 4,194,304 / wv 4,194,304; state codes 6,103,040 (uint8) / aux 12,279,040 (fp16) / PW qp 786,432 + qv 786,432 (uint8) / qps 24,576 + qvs 24,576 (fp32); full lists in arena.json "buffers". KV bytes per token = (arena(16,384) − arena(2,048)) / 14,336 = 6,656, linear at 3,072 … 17,408 (checked). D heads by bit width: 16:328, 8:281, 6:95, 4:37, 2:7, 32:20; G: 16:341, 8:424, 6:3.
Gating peak at n_in + n_gen = 8,100: 86.0 MB (D and G, per decision cases); on the E-0128 p12 rows: D 89.16, G 92.75 MB (ledger report column 91.28 / 94.88: gating is 2.1 MB below the ledger; dev-to-held-out error 0 here because the known-answer rows are the dev rows; the real run's errors are in verdict_record.json dev_to_heldout). Memory gate on those rows: D ≤ 96 ✓, G ≥ D − 3 ✓.

## Reference match (issue 2; results/smoke/ref_compare.json, pu_{D93,G93}ref.jsonl)
Same items (algebra|1168 n_in 34, algebra|770 n_in 51 from fresh120_p12; both 2-4K), seed 0, cap 16384, same worker e137acc.sh / run131.py (v125-fq) / plans / state-bytes args as the p12 rows, vs the existing acc12 rows pu_D93 / pu_G93 (src acc12/D93_pm.jsonl, G93_pm.jsonl):
| arm | item | n_in new/old | n_gen new/old | value new/old | cap hit | same tokens (common prefix) |
|---|---|---|---|---|---|---|
| D93 | algebra|1168 | 34/34 | 1263/1115 | 1/1 | no/no | no (265) |
| D93 | algebra|770 | 51/51 | 1112/1069 | 1/1 | no/no | no (135) |
| G93 | algebra|1168 | 34/34 | 1613/1819 | 1/1 | no/no | no (265) |
| G93 | algebra|770 | 51/51 | 1007/668 | 1/1 | no/no | no (97) |
Input token counts, plans, kv K3, state bytes args (20,004,192 / 19,998,304), GPU type (RTX PRO 6000), scorer and gold answers are identical; both rows of each item are correct with the same final boxed answer. Token trajectories diverge (batch of 2 rows vs the 120-row p12 batch changes bf16 sums; known from E-0128: resumed/changed batches change gen_ids), so n_gen differs: this is a same-answer, same-score reference, not a bitwise one. A rerun of the same 2-row batch reproduced the previous 2-row run exactly (n_gen 1263/1112/1613/1007 both times). Stored bytes: the worker's state-bytes arg equals the registered plan bytes; the packed engine's per-row store is 96 B (D) / 96 B (G) lower (20,004,096 / 19,998,208). Model revision / dtype: q35_4b_w4awqclipstd_bf16 in both. Backend: arena run sdpa; accuracy path = vLLM fake-quant run131.
Scored contrast through the production path (finalize.sh FIN_MODE=ref, 2 items x 1 seed): D−G = 0.0 pt (all four rows correct), verdict 'defeat' (upper bound 0 ≤ 0 on a degenerate sample: with zero variance the registered rule returns defeat; a note for the PI, not changed). results/smoke/ref/verdict_record.json.

## Sanity / known-answer (E-0128 p12 rows through finalize.sh, results/smoke/ka/)
Expected D−G = +4.6 pt; actual **+4.583 pt**, tolerance ±0.1: PASS (D 78.75 %, G 74.17 %; one-sided bounds [+1.875, +7.50]; verdict accept; gating peaks D 89.16 / G 92.75 MB, ledger 91.28 / 94.88 MB).

## Decision cases (through finalize.sh, results/smoke/cases/decision_cases.json; synthetic rows on the 240 frozen items x 4 seeds, n_in 100, n_gen 8000; gating arena from results/smoke/arena.json)
| case | expected | actual (finalize exit) |
|---|---|---|
| a D>G clear | accept | accept (0) |
| b D<G clear | defeat | defeat (0) |
| c equal | unconfirmed | unconfirmed (0) |
| d gating D 97.0 MB (> 96; arena +11 MB both arms, ledger args unchanged) | unconfirmed (memory) | unconfirmed (memory) (0) |
| e gating G 80.0 vs D 86.0 (< D − 3; G arena −6 MB, ledger unchanged) | unconfirmed (memory) | unconfirmed (memory) (0) |
| f one G seed missing for 10 items | incomplete | incomplete (5) |
| g small gap (+1.35, lower −2.08) | unconfirmed | unconfirmed (0) |
| h known +20 pt | accept, diff within 3 SE of 20 | accept, +19.9 (0) |
| i ledger would fail (D state +12 MB) but gating passes | accept (ledger is report-only) | accept (0) |
| j whole G arm missing | no verdict, exit 4 | exit 4, no verdict_record |
| k G missing 10 items (all seeds) | incomplete | incomplete (5) |
All 11 pass.

## Production scorer
scripts/score.py experiments/E-0137 --results results/smoke: verdict none, problem "no ```predictions block with rows in prereg.md" (the locked prereg has none; results/smoke/score.out). The registered verdict is results/verdict_record.json written by finalize.sh (analyze137.py), as the prereg's "Verdict of record" says. per_unit.jsonl rows carry metric / group / unit / value / split / by{arm, bin, budget}; ran_on is in the worker rows (pu_*.jsonl: RTX PRO 6000).

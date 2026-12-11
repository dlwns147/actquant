status: done_exec_1   # CPU re-analysis written; E-0100 arms partial -> rerun `bash experiments/E-0104/code/run104.sh` when they finish

# Report E-0104

Note on ids: the prompt file names experiments/E-0086 in its generic rules; the "This call" paragraph and the prereg are E-0104, so everything is written under experiments/E-0104 (E-0086 untouched; its report.md was not created or edited).

## Milestones
- [x] code written: code/classes104.py (classes, thresholds, onset; runs on gs15 in aqrl_main, CPU), code/tables104.py (tables), code/run104.sh (one-command rerun)
- [x] sanity: fp capped rows' tail repeat ratio is bimodal (26 rows 0.04-0.26, 9 rows 0.98-1.00), the fitted threshold sits in the empty gap (see below)
- [x] run on every available arm (inventory.json: rows read per file)
- [ ] E-0100 arms S5 (not started), R / K / K2 / S / Sb (partial, finished items only): rerun needed

## Calls
- 2026-12-12 exec_1: wrote code/{classes104.py,tables104.py,run104.sh}, ran classes104 on gs15 (aqrl_main, CPU, 16 procs, ~4 min), wrote results/{per_item.jsonl,thresholds.json,inventory.json,tables.md,transitions.md,examples.md}, this report. Changed only inside experiments/E-0104 (plus the gs15 scratch dir /SSD/actquant_rloop/E-0104, deleted at the end). prereg.md / prereg.lock untouched.

## exec_1
**Data.** Qwen3.5-4B W4 awqclipstd, 32K cap, MATH L3-5, 400 items (E-0090 200 + new200): fp (E-0096 fp e90 + E-0097 fp new200), KV3 (E-0096 e90 + E-0097 new200), uniform KV2, knap, grid, knap_long, progressive (E-0097, 400 each), A0 = W4 + bf16 KV (E-0098, 400); E-0096 KV4 and KV2+PACE48 (e90 only, 200); E-0100 R / K / K2 / S / Sb (63 / 42 / 37 / 12 / 42 rows so far; S5 absent). Row counts per file: results/inventory.json.

**Thresholds (fitted on fp capped rows only, frozen, results/thresholds.json).** Tail repeat ratio rep4k (fraction of the last 4,096 tokens whose 8-gram occurred within the previous 2,048 tokens). 35 fp capped rows: 26 between 0.04 and 0.26, 9 between 0.98 and 1.00; Otsu split LOOP_T = 0.630 (no fp row lies in 0.26-0.98, so the split is not sensitive to the fit). Delayed finish: finished, n > 2 x fp_n and n > fp_n + 4,096 (fp has none by definition). Classes: C finished-correct, W finished-wrong, D delayed finish, L persistent loop (capped, rep4k >= 0.630), N capped non-loop.

### Class distribution per arm (counts; fp on the same items in tables.md)
| arm | n | C | W | D | L | N | acc | capped | median tokens |
|---|---|---|---|---|---|---|---|---|---|
| fp | 400 | 341 | 24 | - | 9 | 26 | .853 | .087 | 8,822 |
| A0 bf16 KV | 400 | 270 | 15 | 47 | 6 | 62 | .785 | .170 | 12,918 |
| KV4 (e90) | 200 | 139 | 5 | 15 | 7 | 34 | .770 | .205 | 12,023 |
| KV3 | 400 | 256 | 16 | 49 | 14 | 65 | .755 | .198 | 13,050 |
| KV2 uniform | 400 | 211 | 13 | 59 | 29 | 88 | .660 | .292 | 16,828 |
| KV2+PACE48 (e90) | 200 | 63 | 4 | 44 | 25 | 64 | .525 | .445 | 26,264 |
| knap | 400 | 240 | 19 | 50 | 16 | 75 | .718 | .228 | 14,218 |
| grid | 400 | 229 | 14 | 63 | 18 | 76 | .723 | .235 | 15,096 |
| knap_long | 400 | 238 | 17 | 53 | 24 | 68 | .718 | .230 | 14,134 |
| progressive | 400 | 225 | 13 | 61 | 27 | 74 | .703 | .253 | 16,456 |
| E-0100 R/K/K2/S/Sb | 63/42/37/12/42 | all C but one W (K) | 0 | 0 | 0 | | | 0 | rows exist only for items that finished: **no class reading possible** |

### Paired transitions from fp (items fp-correct, n = 341; KV4 / KV2p: 175 on e90): destination shares (results/transitions.md, section A)
| arm | stay C | -> W | -> D | -> L | -> N |
|---|---|---|---|---|---|
| A0 bf16 KV | 75% | 1% | 13% | 1% | 9% |
| KV4 | 75% | 1% | 9% | 4% | 12% |
| KV3 | 71% | 2% | 13% | 4% | 11% |
| KV2 | 60% | 1% | 15% | 8% | 17% |
| KV2+PACE48 | 33% | 2% | 24% | 13% | 29% |
| knap / grid / knap_long / progressive | 66 / 64 / 66 / 62% | 3 / 2 / 1 / 1% | 14 / 17 / 15 / 17% | 4 / 4 / 6 / 6% | 13 / 13 / 12 / 14% |

Chains (transitions.md C): KV4 -> KV3 -> KV2p on 200 items: C-C-C 47, C-C-D 28, C-C-N 24, C-C-L 13, N-N-N 16. fp -> KV3 -> KV2 on 400: C-C-C 170, C-C-D 36, C-N-N 26, N-N-N 22, C-C-N 21.

### Facts read from the tables
- **Prediction 1 (KV2: fp-correct -> persistent loop, not finished-wrong).** Half holds. fp-correct -> W is 1% under KV2 and every other arm (the "not finished-wrong" part holds). But -> L is 8% (27 / 341; 13% under PACE48), smaller than -> N (17%; 29%) and -> D (15%; 24%). The main fate of a lost fp-correct item is capped non-loop or delayed finish, not a loop.
- **Loop share of capped rows is flat.** L / (L + N): fp 9/35 = .26, KV4 .17, KV3 .18, KV2 .25, KV2p .28, knap .18, grid .19, knap_long .26, progressive .27; A0 (bf16 KV, no quantization) .09 (6/68). Caps rise with KV compression (fp 8.7%, KV4 20.5%, KV3 19.8%, KV2 29.2%, PACE 44.5%) mostly as N and L together; with 3-9 L rows in the small arms the share differences between KV4 / KV3 / KV2 are within counting noise (not tested).
- **Delayed finish is not specific to KV bits.** D is 12% (47) under A0 (bf16 KV, nothing quantized), 8% (KV4, e90), 12% (KV3), 15% (KV2), 22% (PACE). A0 differs from fp by engine and KV dtype only, so about 12% D is already produced without KV quantization; the KV2 increment over A0 is +3 points, PACE +10. fp -> A0 alone costs 85% -> 68% C (acc .853 -> .785) with no quantized cache. The fp row is not a clean control for the quantized-cache effect: A0 is (compare KV rows with A0 as well as fp).
- **Where the damage sits, by fp-length bin (tables.md section 2).** D sits in items with fp length < 16K (fp < 4K: 20-24% D under A0 / KV3 / KV2; D = 0 in the 16-32K and cap bins because delayed finish needs room below the cap). Caps sit in long items: fp 16-32K bin: capped N + L = 40% (A0), 44% (KV3), 62% (KV2), 83% (PACE); fp-cap bin: 9 fp loops and 26 N; A0 finishes 10 of those 35 correctly, KV2 7, KV3 11. Loop prevalence (L) under KV2 by fp bin: 6/76 (8%, < 4K), 6/106 (6%, 4-8K), 7/101 (7%, 8-16K), 8/82 (10%, 16-32K), 2/35 (cap); KV3: 5, 6, 1, 1, 1; A0: 2, 2, 1, 1, 0. KV2 has more L than KV3 / A0 in the 8-16K and 16-32K bins (7-8 rows each); the differences rest on those few rows.
- **By level (tables.md section 3).** Level 3 under KV2: L 10% (15 / 148) vs Level 3 fp 3%; see the file for L4 / L5.
- **fp loops disappear under A0.** 9 fp loop items (rep4k >= .98): 8 finish correctly under A0 (transitions.md fp -> A0, row L). fp's loop share (.26) is therefore partly an fp-engine property, not a KV one.
- **Loop-onset positions (tables.md section 5; capped rows with a sustained repeat suffix).** Onset median 7,900 (fp, 9 rows), 16,136 (A0, 6), 14,766 (KV4, 7), 10,338 (KV3, 14), 14,198 (KV2, 29: 3 < 4K, 14 in 4-16K, 12 > 16K), 23,324 (PACE, 25: 20 > 16K), knap 8,659, grid 16,444, knap_long 15,130, progressive 12,810. Median onset / fp length (fp finished): A0 2.50, KV4 2.56, KV3 2.43, KV2 1.32, PACE 1.37, knap .82, grid 1.58, knap_long 1.78, progressive 1.11: loops start after the length at which fp finished (ratio > 1 in 8 of 9 arms; knap .82). By fp bin the onset rises: < 4K 8.3K, 4-8K 10.5K, 8-16K 18.5K, 16-32K 21.3K, cap 26.2K.
- **Signals before onset.** Margin median in the 1,000 tokens before onset vs the first 1,000 after: KV2 5.50 vs 4.88, KV3 3.44 vs 4.35, KV4 4.50 vs 6.00, A0 3.94 vs 4.31, PACE 5.75 vs 5.56; entropy mean before / after: KV2 .439 / .448, KV3 .544 / .506, A0 .522 / .498. No consistent drop of margin before onset; fully-periodic tails have margin median 14.4 and entropy .020 (L, all non-fp arms pooled), against N 5.62 / .394, C 8.56 / .278, D 8.50 / .280, W 9.44 / .238 (tables.md section 6). Windows are fixed and recorded; no per-item lead-time claim is made.
- **State compression (E-0100 S / Sb vs R, KV3 K, KV2 K2): not answerable yet.** The E-0100 rows on disk are the items that finished first (median 2.4-3.1K tokens, 100% C). Prediction 2 (state compression -> delayed finish) is untested: 0 D rows among 12 / 42 rows is expected from selection alone. S5 has no rows.

### Where claims fail / limits
- fp is a different engine and state / KV dtype from A0 and all quantized arms (E-0096 e96-fp, E-0097 fp); the class changes from fp mix quantization and engine / bf16 effects. Only A0 -> KV arms isolate cache precision, and A0 and the KV rows are not the same engine in every case (E-0097 KV arms vs E-0098 A0): not checked here.
- KV4 and PACE rows cover e90 (200 items); they are compared with fp on the same 200 items (tables.md section 1).
- Counts of L are small (6-29 per arm); no interval was computed for class shares in this call.
- E-0100 arms: partial, finished-first items; S5 absent.

### Examples (3 per class: results/examples.md, chosen by md5 order, none picked by hand). Quoted from it:
- **D, delayed finish:** knap_long, math|420, fp 1,529 tokens, knap_long 5,648 tokens, acc 1, tail margin 6.50, entropy .381; ends "...the y-intercept of $Q(x)$ is 1. (Note: This corresponds to the point $(0, 1)$). \boxed{1}<|im_end|>". Also math|1632 (fp 11,164 -> 28,023, correct, margin 9.88) and math|2358 (fp 7,793 -> 17,964, correct).
- **L, persistent loop:** KV2 math|3425 (fp C, 20,077 tokens), 32,768 tokens, rep4k 1.00, onset 9,964, tail margin 14.25, entropy .000, tail "Wait, wait. Wait, wait. Wait, wait. ..."; A0 math|2912 (fp W), onset 14,921, tail "Wait, I'll box $(1.5, -2.5)$. Wait, I'll box $(-2.5, -2.5)$. ..."; KV2 math|1632 (fp C, 11,164 tokens) onset 27,469, tail "Okay. I'm done. Final Answer: 35. I'll write the solution. Okay. I'm done. ..." (the item KV2 loops on finishes correctly under knap_long, above).
- **N, capped non-loop:** knap_long math|3521 (fp C 17,665), rep4k .47, tail "Wait. * Wait. * Wait, indices ..." (partial repetition, below the threshold), margin 7.81; KV2 math|3122 (fp C 14,979), rep4k .11, tail still deriving ("Possible exponents ... So no solution."), margin 6.25, entropy .317; KV3 math|2025 (fp also capped), rep4k .12, margin 2.88, entropy .595.
- **C / W:** results/examples.md (A0 math|2827 C at 26,153 tokens vs fp 13,848; KV3 math|3029 W where fp was also W; knap_long math|669 W with fp W).

## Deviations from the prereg
- Prereg lists margins / entropies "before onset where recorded": done in 1,000-token windows (constants, not tuned).
- Prereg E-0100 arm S5 and the full E-0100 arms: not available yet (rows partial); rerun command below.
- Loop-onset constants (0.8 suffix fraction, 8-gram, lookback 2,048, tail 4,096) are design constants fixed in code before reading arm labels; only LOOP_T was fitted (fp capped rows). Thresholds did not need adjusting after seeing other arms.

## Problems / what a rerun needs
- When E-0100 arms finish (R, K, K2, S, Sb, S5; rows on gs15 /SSD/actquant_rloop/E-0100/raw and the cluster copy /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0100/raw): `bash experiments/E-0104/code/run104.sh` (from the project root; copies the cluster-side rows to gs15, runs in aqrl_main on CPU, ~4 min, pulls results, rebuilds tables). S5 is picked up by the file name S5_<e90|new200>.jsonl.
- Until then the state-compression prediction and the R -> K -> K2 / R -> S / R -> Sb transitions have no unbiased rows.

## Cleanup
Deleted: gs15 /SSD/actquant_rloop/E-0104 (12 MB: copy of E-0100 cluster rows, scratch outputs, torch cache). Left: results/ (3.7 MB: per_item.jsonl is the full record; text heads / tails only, not full text), code/. No GPU used, no job on a queue, no background process.

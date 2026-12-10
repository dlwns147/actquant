# Audit E-0095

## Recomputed verdict

**HOLD C-0162 under the locked decision table.** The sequential clipping recipe reduced 16K thinking accuracy on Qwen3.5-2B by **8.33 percentage points**. Qwen3.5-4B went in the opposite direction, **+4.33 points**, and met the registered NO HARM rule. Both dense checkpoints also met NO HARM. All four cells resolved. HOLD follows from the table’s “anything else” row for this combination.

The two machine-readable rows alone imply **PROMOTE**. The 2B win row meets its point threshold and the dense 4B kill row misses its threshold. That shortcut omits the 4B hybrid result required for C-0162. The prereg explicitly gives the four-model decision table precedence.

## Per level and outputs

I paired the accuracy records in `per_unit.jsonl` by model, endpoint and item ID. Each line below has 300 pairs. Counts are clipped / AWQ-only. The discordant counts give clipped-only correct / AWQ-only-only correct. Differences and intervals are in percentage points.

| Model | GSM8K endpoint | Correct | Discordant | Difference | Paired 95% interval | Registered reading |
|---|---|---:|---:|---:|---:|---|
| Qwen3.5-2B | Sampled thinking, 16K | 106 / 131 | 29 / 54 | −8.33 | [−14.00, −2.67] | HARM · win row |
| Qwen3.5-4B | Sampled thinking, 16K | 243 / 230 | 31 / 18 | +4.33 | [0.00, +9.00] | NO HARM · prior 4B effect failed to transfer |
| Qwen3-4B | Sampled thinking, 16K | 279 / 279 | 6 / 6 | 0.00 | [−2.33, +2.33] | NO HARM · kill row misses |
| Qwen3-1.7B | Sampled thinking, 16K | 262 / 266 | 8 / 12 | −1.33 | [−4.33, +1.67] | NO HARM |
| Qwen3.5-2B | Greedy non-thinking, 1K | 203 / 215 | 21 / 33 | −4.00 | [−9.00, +1.00] | Control includes zero and material harm |
| Qwen3.5-4B | Greedy non-thinking, 1K | 269 / 264 | 12 / 7 | +1.67 | [−1.00, +4.33] | Control includes zero |
| Qwen3-4B | Greedy non-thinking, 1K | 254 / 250 | 17 / 13 | +1.33 | [−2.00, +5.00] | Control includes zero |
| Qwen3-1.7B | Greedy non-thinking, 1K | 227 / 227 | 24 / 24 | 0.00 | [−4.33, +4.33] | Control includes zero |

I recomputed all eight point differences and discordant counts. I inspected all eight bootstrap intervals in `tables.md` and cross-checked the four thinking intervals against `metrics.json`. I did not rerun the bootstrap. The 2B hybrid interval contains −5, so the magnitude could be smaller than five points. It meets the actual HARM rule because the **point** is at most −5 and the **upper bound** clears −2 by 0.67 points. Dense 1.7B clears the NO HARM lower-bound threshold by the same 0.67 points. The 4B hybrid interval includes zero, so its NO HARM result does not establish an improvement.

The arm-level outputs explain why the two hybrids received different classifications. Values below are clipped / AWQ-only. The final column gives the median item-level logit margin and the median item-level mean entropy.

| Model, endpoint | Capped | Finished wrong | Tokens, mean | Tokens, median | Margin · entropy |
|---|---:|---:|---:|---:|---|
| Qwen3.5-2B, think | 193 / 163 | 1 / 6 | 13,135 / 12,127 | 16,384 / 16,384 | 3.88 / 3.50 · .578 / .619 |
| Qwen3.5-4B, think | 53 / 62 | 4 / 8 | 7,514 / 7,120 | 6,613 / 5,063 | 4.12 / 5.56 · .539 / .461 |
| Qwen3-4B, think | 0 / 0 | 21 / 21 | 2,490 / 2,685 | 1,739 / 2,082 | 6.88 / 5.88 · .264 / .298 |
| Qwen3-1.7B, think | 0 / 0 | 38 / 34 | 2,599 / 2,634 | 1,907 / 1,812 | 7.12 / 7.19 · .238 / .248 |
| Qwen3.5-2B, greedy | 29 / 28 | 68 / 57 | 425 / 450 | 352 / 387 | 7.38 / 7.31 · .231 / .243 |
| Qwen3.5-4B, greedy | 12 / 13 | 19 / 23 | 390 / 391 | 348 / 356 | 10.50 / 11.00 · .130 / .118 |
| Qwen3-4B, greedy | 1 / 5 | 45 / 45 | 295 / 308 | 280 / 283 | 13.62 / 12.81 · .114 / .128 |
| Qwen3-1.7B, greedy | 3 / 2 | 70 / 71 | 331 / 291 | 300 / 276 | 11.75 / 11.75 · .137 / .138 |

On 2B thinking, **30 extra caps and five fewer finished wrong answers account for all 25 lost correct answers**. Open-thinking caps rose from 163 to 189, and four clipped outputs capped after closing thinking. On item 23 the clipped model was still enumerating candle-burning times beyond 300 hours at token 16,384. AWQ-only finished with the correct 8 cm in 1,592 tokens. An independently selected raw case, item 8, reached the cap with thinking open despite mean top-token probability .924 and median margin 11.125. High token confidence coexisted with failure to finish. On the 2B greedy control, 11 of the 12 lost correct answers instead came from additional wrong numbers.

On 4B hybrid thinking, clipping produced nine fewer caps and four fewer finished wrong answers, accounting for the 13 additional correct answers. Individual failures still occurred. On item 15 the clipped output had already calculated the correct profit of 125 but stayed in reasoning until the cap. AWQ-only returned a boxed 125 and stopped. Neither dense model capped a thinking output in either arm. Raw clipped dense examples included item 79 on 4B and item 96 on 1.7B, both with closed thinking, a stop, and an extracted answer matching gold.

## Validity

- **Coverage — FAIL for the full arm list, PASS for the decision rows.** All four models have 300 paired items for each W4 comparison at both endpoints. The prereg also lists a BF16 reference arm. The full launcher ran two W4 arms, so absolute loss against BF16 cannot be scored.
- **Production scorer — PASS for the recorded path.** Both runners call `score66.score` on generated token IDs. Finalization uses its `correct` field. The smoke contrast changed one of two outcomes and produced the expected −0.50. The imported `score66` implementation was unavailable for an independent parser audit. The verified endpoint is stopped, extracted numeric accuracy. Strict boxed-format compliance was not scored.
- **Fit/evaluation separation — PASS at the recorded dataset and split level.** The builder fits on Pile validation text, smoke uses GSM8K train items, and sampled full-run raw rows identify the test split. The first eight evaluation items informed the timing pilot. I found no code path fitting the weights to their answers. Corpus-level deduplication was not verifiable.
- **Matched baseline and registered rival — PASS for the recipe comparison.** Both arms use asymmetric W4, group size 128, matched items, endpoint settings and item-indexed sampling seeds. The comparison switches the sequential build from scale search alone to scale search plus asymmetric clipping, with direct clipping skipped for `q_proj`, `k_proj` and fused `in_proj_qkv`.
- **Build sanity — FAIL for exact tensor isolation.** The clip flags match the registration on all models, and the baseline directly clips zero linears. Later layers are calibrated on each arm’s own quantized activations. Consequently 17 of 18 exempt fused QKV tensors differed on Qwen3.5-2B, and 35 of 36 exempt Q tensors differed on Qwen3-4B. The registered expectation that only directly clipped tensors differ is false.
- **Runner sanity — FAIL for the literal state-dtype specification.** Dense and hybrid KV were BF16. Hybrid convolution state was BF16 and recurrent state was native FP32 in both arms. Finished and capped classifications are evidenced in production. The smoke record itself lacked a finished dense thinking example.
- **Smoke-to-full identity — FAIL to verify exactly.** Smoke and production identify the same runner and scoring paths. The smoke note supplies a code hash, but I could not establish a matching full-run hash. The named `results/smoke/manifest.md` was absent. The full-run decision uses the production rows independently of the copied-arm smoke fixture.
- **Job reconciliation — FAIL.** Full A and B log exit 137. Parallel C and D log exit 0, yet the ledger contains reconciliation records claiming no exit stamp for C and D. The guard also has an unknown end record. The ledger does not establish a consistent exit history for every run. The completed paired item records independently establish decision-cell coverage.
- **Prereg lock — PASS.** The prereg bytes hash to `486d5d9b3b5333bedae8be3c248fbb0ed16e5bf7117a55c74002f9412047e22a`, matching `prereg.lock`.
- **Aggregates and figures — PASS for the decision quantities.** The four `metrics.json` differences, discordant counts and classifications agree with the production item pairs and governing predicates. The endpoint table agrees on all eight point differences. No result figure was present.
- **Citations and published comparison — PASS for source identity.** The prereg supplies no published reference-number row or tolerance, and `related.md` is empty. I verified the AWQ and GSM8K paper titles. The observed arm is a local sequential W4 recipe evaluated with dequantized weights. There is no registered published value against which to compute a reproduction difference or interval. [AWQ, MLSys proceedings](https://proceedings.mlsys.org/paper_files/paper/2024/hash/42a452cbafa9dd64e9ba4aa95cc1ef21-Abstract-Conference.html) · [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168)

The internal E-0086 comparison is distinct from a published reproduction. Its quoted 4B effect was −9.7 points under KV4 + PACE48. The present weights-only effect is +4.33 points, a **+14.03-point change**. E-0086 paired item records were unavailable here, so I could not compute uncertainty on that change or attribute it separately to KV, state, or their interaction.

```audit
pass: false
verdict: hold
interval: "Paired 95% intervals in percentage points, clipped minus AWQ-only, GSM8K thinking at 16K. Qwen3.5-2B −8.33 [−14.00, −2.67], Qwen3.5-4B +4.33 [0.00, +9.00], Qwen3-4B 0.00 [−2.33, +2.33], Qwen3-1.7B −1.33 [−4.33, +1.67]. Point estimates independently recomputed, bootstrap intervals inspected."
full_run_verified: true
scope: "On these 300 paired GSM8K test items with sampled thinking capped at 16,384 tokens, enabling the local sequential W4-g128 clipping recipe met HARM only on Qwen3.5-2B. Qwen3.5-4B and both tested Qwen3 dense checkpoints met NO HARM. The contrast includes downstream recalibration and uses native FP32 hybrid recurrent state."
published: []
blocking:
  - class: D
    flip: "promote from the two machine-readable rows -> hold on C-0162 under the governing table"
    bound: "Qwen3.5-4B gained 13/300 correct, +4.33 points [0.00, +9.00]. C-0162 requires HARM on this checkpoint."
    finding: "The automated win checks only the 2B hybrid. Its kill row checks only dense 4B. Both can give the machine a promotion while the four-model conjunction fails."
    fix: "Derive the claim verdict from all four registered model predicates. Retain the 2B HARM as a checkpoint result."
nonblocking:
  - class: V
    flip: "hold -> hold, scoped to the sequential recipe"
    bound: "17/18 exempt fused QKV tensors differed on Qwen3.5-2B; 35/36 exempt Q tensors differed on dense Qwen3-4B."
    finding: "Direct clip exemptions hold, but arm-specific downstream calibration also changes exempt weights. The accuracy difference cannot isolate clipping at fixed scales and fixed exempt tensors."
    fix: "Record the effect as enabling clipping during sequential calibration. Reserve a direct-tensor attribution for a build with shared calibration inputs and frozen scales."
```
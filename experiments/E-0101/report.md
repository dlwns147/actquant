status: done        # gate decision: RETURN FOR REVISION (steps 1 and 4 run; steps 2-3 not run, see "Not run")

# Report E-0101

## exec_1 (2026-12-12): feasibility of the joint deployment decision for K1

**Decision (computed from the numbers below): return the deployment claim for revision before the main run.**

### Step 1: eligible items (code/price101.py reads E-0099 manifest.json; results/count.json)
Criterion: input >= 16,384 tokens after template, and n_in + 32,768 <= the model's context limit in the manifest.

| model | cell | context limit | pool | >=16K | >=16K and fits 32K decode cap |
|---|---|---|---|---|---|
| dense Qwen3-8B | every long-input cell (lbv2, html_2k, RULER x4) | 40,960 | 104 (lbv2) | 104 | **0** |
| hybrid Qwen3.5-4B | lbv2 | 65,536 | 159 | 159 | **89** (88 documents) |
| hybrid | html_2k | 65,536 | 20 | 20 | 10 |
| hybrid | RULER mk3 / vt / cwe / qa_2 | 65,536 | 300 each | 300 each | 300 each |

- Target was 700 items. The only long-input item set with a CoT / reasoning use (LongBench v2) gives **89 on the hybrid and 0 on dense**. Dense fails because n_in is >= 16.4K and 16.4K + 32.8K exceeds 40,960.
- E-0099 ran LongBench v2 and RULER **non-thinking, with caps of 1,024 or less**. No thinking-mode, 32K-cap run exists on these items, so how often they reach the cap is not measured.
- "Prompt-dependent" is true by construction for LongBench v2 and RULER (the answer is in the document). No no-context control was run, so the share answerable without the prompt is not measured.
- RULER can be generated in any number and fits, but it is retrieval with answers of at most 128 tokens, not long-output reasoning. It does not match the K1 workload.

### Step 4: pricing (results/pricing.md; paired binary outcomes, var = (d - delta^2)/n, 95% two-sided)
- KVTuner non-inferiority at -2 points needs n = 9,604 x d (d = discordant share). d = 20%: 1,921 items; 10%: 961; 7.3%: 702; 5%: 481.
- A tie clears -2 only if d <= 0.93% at n = 89, 7.29% at n = 700, 10.0% at n = 960.
- PM-KVQ superiority (+5, 80% power) needs 55 items at d = 2%, 222 at 7.3%, 621 at 20%.
- Budget: the 64 GPU-h cap gives about 960 items for 3 arms, from the unverified figure of about 14 GPU-h per 700 items per arm (72 GPU-s per item and arm; 6 GPU-h kept for the causal part). This is an extrapolation from E-0097, not measured here.
- With the eligible pool of 89 (hybrid only), the half-width at a tie is 2.94 points at d = 2%, 4.65 at 5%, 6.57 at 10%, 9.29 at 20%. The -2 margin is out of reach at any plausible d. With 48 pilot items it is 4.0 to 12.7 points.
- With a pool as large as the budget allows (960 items), the KVTuner margin is decidable only if d <= 10%. The prereg has no measured d between two such arms. The 20% in the repair is the gate's arithmetic.

### Gate action
- The named rule: "If it cannot distinguish an acceptable tie with KVTuner within budget, return the deployment claim for revision." It cannot: the eligible pool (89, hybrid only) fixes the half-width at 2.9 points or more, and no discordance above 0.93% passes.
- PM-KVQ superiority alone is priceable (about 222 items at d = 7.3%, 621 at d = 20%), but only the 89-item pool exists for the reasoning workload.
- Smallest changes that would make the claim decidable (for the PI): (a) widen the -2 margin to what 89-160 items can resolve (about +/-6 to 9 points) and state the claim as superiority only; or (b) a larger eligible pool of long-input reasoning items (more than 700 at >= 16K with a 32K cap that fit one context limit; LongBench v2 has 503 items in total); or (c) lengths whose input plus cap fit dense Qwen3-8B's 40,960 context (n_in <= 8,192).

### Not run (steps 2 and 3)
- Source-split arm (step 2) and the 48-item x 3-arm B16 pilot at the 32K cap (step 3) were **not built or run**. No peak, throughput or paired discordance was measured, and no GPU was used.
- Reason: the gate decision depends on the count (89) and not on the pilot's discordance, which would have to be below 0.93%. Building a source-split packed arena (a different width for prompt and trace rows inside packed98.py's per-layer arena, whose A3 stored-vs-fake bitwise check and Bmax checks were still pending in E-0098 exec_7) was not justified by this. If the PI wants the pilot anyway (to measure peak, tokens/s and d on the 89), it is a new call.
- Not measured, so unsettled: whether source-split sits at the same B16 peak as PM-KVQ and KVTuner; any discordance; the throughput per item at 32K with 16-32K prompts.

## Milestones
- [x] count (results/count.json)
- [x] pricing (results/pricing.md)
- [ ] source-split arm built and known-answer tested (not run)
- [ ] B16 pilot (not run)

## Calls
- 2026-12-12 · exec_1 · counted eligible items and priced the two comparisons from E-0099's manifest; wrote the gate decision. Files: experiments/E-0101/{report.md, code/price101.py, results/count.json, results/pricing.md}. No file outside E-0101 changed. Note: the prompt's rules name E-0086 as the report path; E-0086 is another experiment's folder and was not touched, so this report is in E-0101. No prereg.lock exists in E-0101; prereg.md was not edited. No jobs.jsonl: no job was launched.

## Cleanup
- Nothing temporary created; no GPU, Slurm or gs15 use. Kept: code/price101.py, results/count.json, results/pricing.md (cited above).

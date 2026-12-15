## K3
- **title:** Does a recurrent (GDN) write signal add eviction value over the strongest attention-based reasoning evictor in a hybrid's attention layers under a byte cap?
- **root_question:** When a per-sequence byte cap forces Qwen3.5-4B (8 attention + 24 GDN layers) to evict attention KV during 8-16K reasoning, does adding a score from the GDN layers' write signals to the strongest attention-based reasoning evictor keep at least 3 pt more MATH accuracy than every eligible non-GDN rule (AvoKV-E, R-KV, random, SnapKV-D) at identical bytes? If not, hybrid eviction should use the best attention-only rule, and D1's remaining headroom must come from bytes per token.
- **contribution:** If the GDN term wins, eviction rules for hybrid models should read the recurrent layers' write signals, because attention read pressure, key redundancy and value payload miss tokens that hybrids need later. D1's cell gains a lever that the width split cannot reach. If it loses, the recurrent-signal line for decode-time eviction is retired at 60-80 % retention. Hybrid serving then adopts the best attention-only reasoning evictor, or random if it ties. Either way, the project's SnapKV-D fallback is replaced or confirmed by a measured contest on this model.
- **source_type:** bridge (our observation x a lit-lit disagreement)
- **source:**
  - **(1) GateSight arXiv:2610.14754, decode table.** Qwen3.8-27B AIME 32K, mean 90.6 vs SnapKV 54.4 / KVzap 86.1. It has no random arm and no reasoning-specific attention evictor, which is the tension. Without it there is no GDN hypothesis.
  - **(2) AvoKV-E arXiv:2610.03007 §5.2, Table 2.** On R1-Distill-Llama-8B MATH-500 at 512 entries: 81.4 vs R-KV 76.6, with 55 vs 78 cap hits. Dense model, full-precision entries, no code. This is the strongest attention-only rival. Without it, the WIN could fire against weaker rules (the pre-gate objection).
  - **(3) R-KV arXiv:2505.24133**, released code at github.com/Zefan-Cai/R-KV (HF and vLLM versions). It is the released reasoning-eviction baseline. Without it, the AvoKV-E re-implementation would be the only reasoning evictor and would carry no reproduction anchor.
  - **(4) Random Attention arXiv:2609.03430.** Random matches the strongest scorer on Qwen3 reasoning. It is the zero-cost rival. Without it, the WIN would not need to beat the cheapest recipe.
  - **(5) E-0118 p1:** the cells' fallback is SnapKV-D. This is the project incumbent.
  - **(6) E-0132 p2:** c = -2.79 per 1K evicted, about -5.5 pt at 96/128 MB. This is a records regression, so step 0 measures the loss directly.
  - **(7) E-0119:** operands are read from the model's own KV (62/64), and a donor state supplies none (0/64). This is mechanism support for why tokens flagged by GDN writes must stay in KV.
  - BreadthKV is no longer cited. It only justified a random arm, which (4) already supplies.
- **first_pass:** Stage-1 entry 1, then the stage-2 candidate. The pre-gate attack (AvoKV-E) changed three things. The comparator set now includes the strongest attention-based reasoning evictors (AvoKV-E, R-KV). The primary method is now "best attention rule + GDN term" rather than a standalone GDN score. The comparator is locked on fresh items as the max of the eligible non-GDN rules. The field decision is unchanged: should hybrid eviction read recurrent signals?
- **thesis:** New: does the recurrent path supply eviction information that attention-side signals (read pressure, redundancy, payload) lack during long generation on hybrids? It serves D1: where the headroom left after the static KV x state cell lies.
- **hypothesis:**
  - **Mechanism.** In a hybrid, the 8 attention layers do exact retrieval of operands (E-0119). The GDN blocks feeding them mark operand arrival with large gated writes into slow heads (GateSight; slow heads matter, E-0074). Attention-side scores see a token only through recent queries (read pressure) or its key/value geometry. A token that will be re-read late, after a long silence, has low read pressure and may look redundant, so AvoKV-E/R-KV evict it, while its GDN write signal stays high.
  - **Method (primary, A+G).** Start from AvoKV-E as published: S = 0.1·N(p) − 0.9·N(r) + 0.05·N(b), with delayed eligibility, 4 sinks and compaction every 128 tokens. Add the term +0.1·N(g), where g_t = Σ over heads h in the feeding GDN block of β_{h,t}·||v_{h,t}||·ā_h/(1−ā_h), with ā taken from the weights (E-0128 p3d). The weight 0.1 equals AvoKV-E's read-pressure weight and is pre-declared, not tuned. g is computed at write time from quantities the GDN kernel already produces and stored as 2 B per token per attention layer.
  - **Alternative (G, standalone GDN score).** This is weaker. It discards key redundancy, which carries AvoKV-E's largest weight (0.9) and is R-KV's core term. If redundancy matters, G loses to AvoKV-E for reasons unrelated to the GDN signal, and that would confound the decision. G is kept only as a dev-stage descriptive arm.
  - **Prediction.** At 96 MB in K3-S30, A+G − max(AvoKV-E, R-KV, random) ≥ +3 pt, mainly via fewer cap hits in the 8-16K bin.
- **rival:**
  - **Rivals.** (a) AvoKV-E/R-KV: attention-side read pressure plus redundancy already capture future need, so the GDN term adds within ±1 pt. (b) Random Attention: all rules tie random within ±1 pt.
  - **Counterexample tests against the WIN** (A+G − max(non-GDN fresh arms) ≥ 3 with LB > 0, no serving disadvantage):
    - AvoKV-E +5.5 over SnapKV-D, A+G +5.8: difference +0.3, fails → AvoKV-E ships.
    - G +3.3 over max(SnapKV-D, random) but AvoKV-E +5.5: G is not the primary arm, and A+G must beat AvoKV-E → fails.
    - Random ≈ AvoKV-E ≈ A+G, all +3 over SnapKV-D: fails → random ships (cheapest).
    - A+G +3.2 over AvoKV-E, but its compaction adds more than 5 % step time over AvoKV-E on the packed engine: the serving clause fails → reported as an accuracy/latency trade, not a WIN.
    - Noise: taking the max over three non-GDN arms biases the comparator upward by about 1 SE, which favours the incumbent. A true +3 may then fail. That outcome is reported as inconclusive, never as a WIN.
- **estimand:** Paired MATH accuracy difference (finalize87, capped = 0, 16K cap) on fresh items at 96 MB in K3-S30, with identical measured ledger bytes: A+G minus the per-run max of {AvoKV-E, R-KV, random}. Step 0 estimates capped minus uncapped in the same cell.
- **poc:**
  - **Units.** 240 fresh MATH items (disjoint from dev and calibration) x 2 seeds, gs15 inside aqrl_main, fast path (E125_FQ), one GPU type.
  - **Step 0 (ceiling).** K3-S30 uncapped vs capped (SnapKV-D) at 96 MB, 2 arms, about 2.5 GPU-h. Stop if capped − uncapped > −3 pt.
  - **Step 1 (dev lock, 120 dev items x 3 seeds).** Implement AvoKV-E from §5.2's formula and R-KV from the released repo. Smoke-check AvoKV-E against its paper on one published row: R1-Distill-Llama-8B MATH-500 at 512 entries, 100-item slice, within ±5 pt of 81.4. Record G vs A+G descriptively. A+G is pre-declared primary regardless. About 3 GPU-h.
  - **Step 2 (fresh contest).** A+G, AvoKV-E, R-KV and random at 96 MB; SnapKV-D is reused from step 0. 4 arms, about 3.5 GPU-h.
  - **Follow-on.** 128 MB, pre-declared, about 3.5 GPU-h.
  - **Total.** About 9-12 GPU-h within one to two 4-h cycles; the per-experiment cap is 64.
- **win_kill:**
  - **WIN** (96 MB, fresh): A+G − max(AvoKV-E, R-KV, random) ≥ +3.0 pt, paired lower 95 % bound > 0, compaction step time no more than 5 % above AvoKV-E's on the packed engine, and no RULER-hard loss beyond 1 SE. Then D1's cell = best static (KV width, state plan) + A+G eviction, which enters the D1 contest vs KIVI g128 / GGA+PW / PM-KVQ at equal measured memory.
  - **KILL:** the upper bound of the difference is below +3, or the step-0 ceiling is below 3. Then the GDN-signal eviction line is retired for D1 at 96-128 MB.
  - **Ship rule under KILL:** the cheapest non-GDN rule within 1 pt of the best becomes the cells' fallback.
    - If AvoKV-E or R-KV beats SnapKV-D by ≥ 3 with LB > 0 and beats random by ≥ 1: the attention-only reasoning evictor replaces SnapKV-D (practice change on hybrids, not a D1 novelty).
    - If random is within 1 pt of the best: random ships.
  - **Inconclusive:** an interval crossing +3 without satisfying WIN is reported as inconclusive. A third seed (+about 2 GPU-h) is the only extension allowed.
  - **Basis for 3 pt:** the batch's minimum useful gain, about 55 % of the records-estimated ceiling.
- **secondary:** Cap-hit rate and 8-16K-bin accuracy per rule. Jaccard overlap of the evicted sets (A+G vs AvoKV-E). For tokens A+G keeps but AvoKV-E evicts: their later attention mass and read-pressure percentile at eviction time (the mechanism predicts low read pressure followed by late re-reads). On capped rows, the first divergence from the uncapped trace after evicting an operand token (E-0119). The G vs A+G dev read. The mid-depth scorer (arXiv:2611.02230) is out of scope.
- **arithmetic:**
  - **Bytes.** g costs 2 B per token per attention layer (fp16) = 16 B per token, about 0.24 % of 6,656 B per token at K3, charged to A+G's ledger. AvoKV-E and R-KV need observation-window queries, like SnapKV-D, charged as in the runner. Random costs 0 B.
  - **Compute.** Exact key-redundancy max-cosine over n candidates is O(n²·d) per KV head per compaction. At n ≈ 10K and d = 256, that is about 2.6e10 FLOP per head; across 8 layers x KV heads per 128 tokens it is the same order as the model's own per-token FLOPs. AvoKV-E, R-KV and A+G pay this equally. R-KV's released code limits it to a candidate buffer, and the same buffer is used for AvoKV-E and A+G. Step time is measured per arm and charged.
  - **Borrowed effects.** AvoKV-E +4.8 over R-KV is from R1-Distill-Llama-8B at 512 entries with full-precision entries (much lower retention than ours). GateSight +36 over SnapKV is from Qwen3.8-27B at 2-4K per-head caps. Random's tie is from dense Qwen3. c is our records regression. None transfers as an effect size.
  - **Precision.** Rule contrasts are zero on non-evicting rows (about 80 %), so paired SE is about 1.0-1.4 on 480 rows (E-0132 p3 pooled 1.0-1.6). 3 pt at LB > 0 needs SE ≤ 1.5. The max-of-three comparator costs about 1 SE of power, which is accepted as conservative.

```repair
repair:
- {id: "K3", answers: ["AvoKV-E omitted; GDN could win vs SnapKV-D/random but lose to AvoKV-E -> comparator is the per-run max of {AvoKV-E (re-implemented from §5.2, smoke-reproduced on one published row), R-KV (released code), random} on fresh items, so a +3.3-vs-SnapKV GDN win that trails AvoKV-E cannot fire", "premise that recurrent signals add information attention-based eviction lacks -> primary arm is now AvoKV-E + GDN term (A+G), so WIN measures exactly the GDN signal's increment over the strongest attention rule", "scoring buffers and compaction time must be charged -> g bytes charged to the ledger; redundancy cost equal across arms via R-KV's candidate buffer; WIN requires step time within 5 % of AvoKV-E on the packed engine", "packed eligibility of AvoKV-E unverified -> implemented in the same K3-S30 packed/fake-quant path with the same protected prompt, sinks and recent group; a failed reproduction smoke is reported as a feasibility result"], changed: "method: standalone GDN score -> GDN term added to AvoKV-E (pre-declared weight); test: fresh contest vs max(AvoKV-E, R-KV, random), SnapKV-D as step-0 incumbent; ship rule names which non-GDN rule replaces SnapKV-D under KILL", dropped: "BreadthKV source (redundant with Random Attention); standalone G demoted to a dev descriptive arm"}
```

```searches
searches:
- {query: "AvoKV-E payload-aware KV cache eviction long reasoning arXiv 2610.03007 (fetched)", where: "arXiv HTML", hits: ["arXiv:2610.03007 AvoKV-E"], open: "no code, no SnapKV/random baselines, full-precision entries, HF prototype (no memory/throughput), no hybrid models"}
- {query: "R-KV redundancy-aware KV cache compression reasoning models github code", where: "web", hits: ["arXiv:2505.24133 R-KV", "github.com/Zefan-Cai/R-KV"], open: "versions report different retention/accuracy headlines; no hybrid results"}
refs:
- {id: "arXiv:2610.03007", title: "AvoKV-E: Payload-Aware KV Cache Eviction for Long Reasoning", url: "https://arxiv.org/html/2610.03007v1", checked: "2026-12-15"}
- {id: "arXiv:2505.24133", title: "R-KV: Redundancy-aware KV Cache Compression for Reasoning Models", url: "https://github.com/Zefan-Cai/R-KV", checked: "2026-12-15"}
papers:
- {id: "arXiv:2610.03007", title: "AvoKV-E: Payload-Aware KV Cache Eviction for Long Reasoning", date: "2026-10", result: "R1-Distill-Llama-8B MATH-500 at 256/512/1024 entries: 68.4/81.4/82.6 vs R-KV 66.8/76.6/81.2, LazyEviction 67.4/76.4/80.0; 32K-cap hits 102/55/50 vs R-KV 105/78/60", assumption: "score = 0.1 read pressure - 0.9 key redundancy + 0.05 value payload (percentile ranks), delayed eligibility 8-32 steps, compaction every 128 tokens; full-precision retained entries", endpoint: "MATH-500, AIME-25 accuracy and cap hits on R1-Distill-Llama-8B, Qwen3-14B", open: "no code, no random/SnapKV arms, no quantized entries, no memory/throughput, no hybrids", contradicts: "arXiv:2609.03430 (scorer matters vs random-tie claim; not tested head-to-head)"}
```

I could not verify:
- AvoKV-E's code: none is released, so its arm is a re-implementation from the paper's formula.
- R-KV's vLLM integration with the project's fake-quant path.
- Whether the K3 cells' fallback in the current runner is SnapKV-D or recency "cap compaction". Step 0 records it.

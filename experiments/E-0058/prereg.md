# E-0058 — Feasibility: wrong records from GDN key-producing weights vs stored K on Qwen3.5-2B (C-0149, T-4)

- Id: E-0058
- Type: feasibility (C-0149 PARK at both gates). It measures the facts the gates named — wrong-record base rate under
  joint W + KV quantization, and the paired discordance between a producer-weight restore and a K-cache upgrade, at two
  lengths, with the resident bytes of each upgrade at two exchange rates. No result on C-0149's matched-bytes contrast.
- Gap: Cheng et al. arXiv:2612.01267 show upstream recurrent layers assemble the attention keys of GDN hybrids, and
  HybridQuant arXiv:2611.38968 finds retrieval bounded by KV precision with BF16 weights; nobody has measured, under
  quantized weights, whether wrong records come from mis-assembled keys (producer weights) or rounded stored K.
- Parent: C-0149 (new); Transformer analogue C-0148 / E-0056 (running); state route C-0145 / E-0057 (running).
- Premises: E-0047 (audit pass): 3-5% whole-wrong records on 4B under 2-bit KV or 4-bit state; G-0164 (too thin there).
- Strongest comparator: the K-cache upgrade (2 -> 8-bit keys on the attention layers; KIVI), arm k8.
- Estimand: (1) excess wrong-record count of the quantized base over FP (paired, of 200 prompts) per length; (2) number
  of prompts where the producer-weight restore and the K-cache upgrade disagree on wrong_record (discordant pairs).
- Hypothesis: with 4-bit weights everywhere and 2-bit keys, the base returns >= 10% excess wrong records at 32K, and the
  two rescues disagree on >= 10% of prompts (they act on different failures), so C-0149's contrast is decidable.
- Rival mechanism: storage account (HybridQuant): wrong records come from K rounding; prodW rescues few, k8 rescues
  most, and they agree except where k8 rescues (discordance = k8-only rescues); or the base has no excess (< 5%).
- Code change: new          # row-level BF16 restores of GDN q/k-producing projections in the E-0047 / E-0057 stack (Opus)
- Inputs: the E-0057 code (experiments/E-0057/code: generator with extended word lists, locked answer rule, newline /
  EOS stops, batch-1 prefill, count bootstrap) and the E-0047 hybrid stack in /SSD/actquant_rloop/work/search_tf5 (weight
  RTN per linear, KIVI on full-attention layers); Qwen3.5-2B at /SSD/huggingface/Qwen/Qwen3.5-2B.
- Units: one fresh lookup prompt exactly as E-0057's (64 records, same generator and answer rule, new seed 58058, hash
  overlap check vs E-0047 / E-0057 manifests: zero), 200 per length (8K, 32K), the same prompts in every arm; a locked
  manifest written before any arm runs.
- Units per arm: 200
- Pairing: paired
- Arms (per length; state BF16, conv state BF16, prefill batch 1 in every arm):
  - fp: BF16 everything.
  - b0 (base): every linear layer (GDN and attention projections, MLP; not embeddings / LM head) RTN 4-bit group 128;
    attention KV with KIVI K2 V4 (G = R = 32).
  - prodW: b0 + BF16 rows of every GDN layer's q- and k-producing projection (the in_proj output rows that become the
    recurrent q and k, before the short convolution; conv weights stay as in b0).
  - attnQK: b0 + BF16 W_q and W_k of the attention layers.
  - k8: b0 with attention keys at 8 bits (values unchanged).
  - prodW_aff(L): b0 + BF16 restore of only the producer rows affordable with k8's extra resident bytes at that length's
    exchange rate (8K: 1 slot; 32K: 8 slots). Byte exchange computed BEFORE any generation; rows ranked answer-free by
    per-row relative RTN rounding error ||W - Q(W)|| / ||W|| (largest first), whole rows only; the row list and bytes
    are locked in results/exchange.json and hashed into smoke.md.
- Scorer: per_unit {metric: wrong_record_<len> | malformed_<len> | correct_<len>, group: <arm>, unit: <prompt id>,
  value: 0/1}. Verdict of record: code/aggregate.py -> results/registered_verdict.json; paired bootstrap over prompts in
  manifest order, numpy default_rng(58001), 10,000 draws, integer net counts, endpoints = 250th / 9,750th sorted values.
  scripts/score.py runs the point rows below beside it.
- Decision (feasibility; per length L): a rescue by arm A on prompt p = b0 gives wrong_record on p and A gives the
  gold answer. AVAIL(L) = net(b0 - fp) >= 20 and lower endpoint >= 11. DISC(L) = number of prompts rescued by exactly
  one of prodW_aff(L) and k8. Length L QUALIFIES when AVAIL(L) and DISC(L) >= 20. Length L CLOSES when net(b0 - fp) <= 9
  with upper endpoint <= 19, or DISC(L) <= 9. WIN when any length qualifies; KILL when every length closes; HOLD
  otherwise. Newly wrong and newly malformed answers (b0 correct -> arm wrong / malformed) are reported per arm and
  length, never counted as rescues. Full prodW and attnQK rescues are descriptive.
  Equal spend: from the pre-generation exchange calculation, a length is TESTABLE only if prodW_aff's realized byte
  increment equals k8's within one producer row; if the producer inventory saturates (full prodW costs less than k8's
  increment minus one row), that length's equal-spend contrast is infeasible: it neither qualifies nor closes, and is
  reported as saturated. AVAIL is evaluated at BOTH lengths whatever their testability; the equal-spend gate applies
  only to the rescue comparison. WIN when a testable length qualifies; KILL (of the locked comparison) when every
  testable length closes (no testable length -> the comparison is infeasible, with the exchange numbers).
- Bytes (reported, both exchange rates): resident bytes of the prodW upgrade (shared weight rows, 4 -> 16 bit) and of the
  k8 upgrade (per-request keys, 2 -> 8 bit incl. scales) at (1 slot, 8K) and (8 slots, 32K); and the fraction of
  prodW rows affordable with k8's bytes at each rate (the design input C-0149's decisive test needs).
- Breakdown: length, arm, failure type, gold record position (thirds), and which record a wrong answer names.
- Recorded: per prompt and arm: generated answer, parsed record, failure type, gold answer-token log-prob and top-5 at
  the first answer token; per arm the relative attention-key error at the query position (vs fp) in each attention layer.
- Sanity test: fp parity with the stock model (max |d| <= 1e-3, 4 prompts); BF16 restore of ALL linear rows in b0
  equals b0 with W16 (logits identical on 2 prompts); answer-rule fixtures as in E-0057; count-bootstrap known answer.
- Threshold basis: 20 net events of 200 = G-0164's 10% bar; the decisive test needs >= 20 discordant pairs to resolve a
  matched contrast near 10 points (paired SE ~ sqrt(d/n)); kill 9 = half.
- Budget: <= 8 GPU-h. Timing premise checked in the smoke: one complete six-arm pass at each length on GPU 3 (generation
  included) must average <= 144 s per (8K, 32K) prompt pair; otherwise the executor stops at status infeasible with the
  measured timing (no length or arm is dropped without a revision). Executor Opus <= $10.
- Where: local gs15 container 163f1ef530de, GPU 3 (both lengths in sequence; 32K first).
- Actions (scope): a length closed by DISC <= 9 retires only the locked rounding-error row-selection rule at that
  rate, not the producer route; the producer route closes only through an availability failure (net <= 9, upper <= 19)
  or a later test of the broader claim. WIN -> C-0149's decisive prereg at the qualifying length(s), with the locked
  prodW_aff vs k8 pair, then carried to 4B dev prompts; C-0149 is parked for lack of events only when BOTH lengths meet the availability closure (net <= 9, upper <= 19);
  a length with sufficient events but saturated spend is recorded as such (the decisive test then needs a common-cap
  estimand there); a DISC closure retires only the row rule (C-0149 stays open for another answer-free selection); HOLD -> reported, no action.

```predictions
- {role: win, metric: wrong_record_32k, group: b0, vs: fp, direction: above, threshold: 0.0975}
- {role: kill, metric: wrong_record_32k, group: b0, vs: fp, direction: below, threshold: 0.0475}
```
- Review 1 issues 1-4: accepted — affordable producer subset locked answer-free before generation (prodW_aff, rounding-
  error ranking) and used in the gate; rescue-based discordance (b0 wrong -> gold), new errors reported separately;
  per-length qualify / close with WIN = any qualifies, KILL = all close; timing premise measured in the smoke (<= 144 s
  per prompt pair for six arms) or status infeasible.
- Revision 1: 2026-12-09 03:2x, the review 1 fixes as the reviewer wrote them (before any data).
- Review 2 issues 1-2: accepted — a DISC closure retires only the locked row-selection rule (the route closes only
  by availability); equal-spend testability per length from the pre-generation exchange (saturated lengths neither
  qualify nor close; none testable -> infeasible).
- Revision 2: 2026-12-09 03:2x, the review 2 fixes as the reviewer wrote them (before any data).
- Review 3 issue 1: accepted — availability judged at both lengths independent of spend testability; parking for lack
  of events needs both lengths to close by availability; the equal-spend gate only governs the rescue comparison.
- Revision 3: 2026-12-09 03:2x, the review 3 fix as the reviewer wrote it (before any data).
- Reviewed: review_4, sha256 2057c2881fa6bcb1d5f24bfabd66ea0e67812956d84a09eb253256d37ea14e67

**Review of the T19 draft (C-0117, length transfer), P stage**

**Summary.** The draft asks whether the same two allocations reverse order when only position indices change, or only when real records are added. That is a clean way to separate "position" from "occupancy". My concerns are about decision value, not about the idea. As written, the six-way conjunction of 5-point margins will probably end in HOLD. The result is also a verdict-only diagnosis of one hand-built pair on one task, so it cannot become a search metric or method. Finally, the first spend is 32 GPU-h without a cheap pilot. I would keep the position-versus-occupancy contrast and change what it is asked to decide.

**Novelty.** I ran one independent search under different terminology: quantized or compressed KV cache, short versus long context evaluation, and position interpolation. I found general evidence that short-context rankings do not carry over to long texts. One study found that texts of 4K tokens or more are more sensitive to weight-only and KV cache quantization than short texts, and that the model ranking differs. [FACT:arXiv:2402.18158] A KV-compression paper (arXiv:2502.01941, title truncated in the results) reports task-dependent degradation. I found nothing on skipped-position probes of a frozen compressed pair. The draft's PoSE citation (arXiv:2309.10400) I did not re-verify myself. The idea is therefore not known to be published, but the surrounding claim, that length changes rankings, is already known. The only new part is the mechanism separation. [INFER]

**Significance.** If C-0118 holds, an outside group could probe long-context ranking cheaply. That is useful only if the probe works as a selector, and the draft says it does not test that. The Charter asks for search metrics or methods, not diagnoses of a hand-built pair. The pair is built by a fixed bit-reversal upgrade rule, which is a heuristic and not a derived quantity. [INFER]

```verdict
pass: false
rank: [gap-proxy-pool, C-0119, C-0118, C-0120]
issues:
  - id: I1
    issue: "The decision rule needs six simultaneous 5-point margins (signs −,+,+ at two caps), each with a standard error of about 3 to 6 points, and it assumes the short-prompt difference is at most −5 points. Nobody has measured that short-prompt difference for this pair. If the two arms are near-tied on short prompts, or the long-prompt effect is under 10 points, all three claims land in HOLD and the 32 GPU-h buys no status change."
    counter_proposal: "Make the primary outcome two difference-in-differences per cap: (long minus short) and (skipped minus short) accuracy gap, each with one paired interval and a 5-point threshold. Drop the sign requirement on the short prompt. Read C-0118 as supported when the skipped contrast is at least 60% of the long contrast, C-0119 when the skipped contrast is under 20% of it, and C-0120 when both are within noise of zero."
    severity: major
    changes: "Turns most outcomes from HOLD into a decision between position-only, occupancy-needed and stable. A null short-prompt gap no longer blocks the verdict."
    replaces: "The six-contrast Bonferroni conjunction and the (−,+,+) / (−,−,+) sign conditions in the predictions block."
  - id: I2
    issue: "The draft goes straight to 256 queries × 12 cells at up to 32 GPU-h, with only a one-item smoke run. It does not know the discordance rate, whether the quantized cache honours skipped rotary indices, or whether the pair differs at all on short prompts. All of those are cheap to learn first."
    counter_proposal: "Stage it. Stage 1 runs 64 queries on the short and long conditions only, plus the one-item rotary and cache-slot check. Stage 2 adds the skipped condition and the remaining queries only if the long-minus-short gap is at least 10 points at some cap. Otherwise record C-0120 as favoured and stop. Expected cost for stage 1 is about a quarter of the budget."
    severity: major
    changes: "A zero-effect pair stops after about 8 GPU-h instead of 32. It also gives an early signal on whether the skipped condition is valid."
    replaces: "The single full 256-query run over all conditions."
  - id: I3
    issue: "The result is a diagnosis of one hand-built pair on one retrieval task. Even a clean win gives no benchmark-free metric or search method, which the Charter and the 12-03 and 12-04 directives require. Nothing in the design tests whether the skipped condition is usable as a selector."
    counter_proposal: "Reuse the stage-1 prompts, but score a pool of about 12 knapsack-independent, byte-equal configurations on short, skipped and long prompts. Fixing the question as 'does the skipped-position ranking predict the long-prompt ranking?' makes the result the first test of a length-transfer proxy, which could be a new metric if it works. Win: Spearman correlation between skipped and long accuracy of at least 0.6, and above the short-prompt correlation by at least 0.2. Kill: skipped correlation at or below the short-prompt correlation. Take the pool from existing independent arms, not from the knapsack's allocations."
    severity: major
    changes: "A positive result becomes a candidate selector to test prospectively. A negative result closes the position-proxy family cheaply."
    replaces: "The single-pair framing and the hand-built key-rich and weight-rich arms for the main test. They stay as the two-arm mechanism probe inside the pool."
  - id: I4
    issue: "Qwen3-8B's native window is about 32K. The long condition uses 32,768 tokens, so the skipped condition sits at the window edge, and the head and tail blocks are the same 16K lengths. Edge effects may mimic a reversal."
    counter_proposal: "Add a 24K-total control with a proportionally shorter gap, or state in the prereg that results at the window edge are labelled as such."
    severity: minor
endorse: []
```

```searches-jsonl
{"query":"KV cache quantization long context evaluation short context does not predict long context degradation; position interpolation vs sequence length effect on quantized cache","where":"web","purpose":"Independent novelty check of the draft's idea under different terminology (quantized cache, short versus long context, position interpolation).","found":[{"id":"arXiv:2402.18158","title":"Evaluating Quantized Large Language Models","relevance":"partial","note":"Reports that longer texts (4K tokens or more) are more sensitive to weight-only and KV cache quantization than short texts, with model-dependent ranking. It does not test skipped positions or frozen-pair ordering."},{"id":"arXiv:2502.01941","title":"Can LLMs Maintain Fundamental Abilities under KV Cache Compression? (title truncated in the search result)","relevance":"low","note":"Reports task-dependent degradation under KV compression. Not read in full."}],"conclusion":"Length-dependent degradation is already documented. No work on skipped-position probes of frozen compressed pairs was found, so the mechanism separation looks open, but the search was a single query."}
```
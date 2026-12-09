I reviewed both candidates. Neither is ready to test: **K1 is PARK** and **K3 is REJECT**.

The folder has no `HISTORY.md`, and `knowledge/` holds only `claims_index.md`. The internal comparison below therefore rests on that index, `experiments/index.md`, `process/theses.md` and `CHARTER.md`. I could not read the outcome files of E-0047, E-0056 or E-0058.

## K1: does retrieval depend on the GDN weights that write the pre-attention spike?

**Nearest published results**
- **arXiv:2608.12149 (Su et al.).** Spikes form just before each full-attention layer through a "write-sink-cancel" process. The abstract says full-attention output gates "strongly attenuate MA magnitudes without eliminating their organization." Qwen3.5 uses gated attention (K3 itself mentions the "fused output gate"). So on the development model the sink the hypothesis depends on may be weak.
- **The paper already links spikes to retrieval.** Connecting each spike to its plateau improves real-world retrieval by 1.1–12.6% without retraining. Spike-to-retrieval is therefore a published link. What K1 would add is only the weight-precision side.
- **Super Weight (Yu et al., arXiv:2411.07191, from memory, not re-checked here).** A single weight in an MLP down_proj creates a "super activation", and removing it destroys the model. Keeping it at high precision makes round-to-nearest quantization competitive. That paper already establishes that you should protect the weights that write massive activations. K1 transfers this to hybrids and adds one new prediction: *where* the writers sit (just before each attention layer) and that this matters for retrieval specifically.

**Nearest internal records**
- C-0148 refuted. G-0168: a W_q/W_k restore only ties the key cache (0.485 vs 0.471).
- G-0164 (from E-0047): 6 of 200 wrong records at 4-bit state.
- E-0058 (running) measures the excess wrong-record count of the quantized base over FP on Qwen3.5-2B. That is exactly K1's precondition.

**Case against**
- **Weak rival (`strawman-rival`).** The project's own records already weaken the W_q/W_k rival (C-0148 refuted, G-0168). The random-layer out_proj arm is a null, not a rival. The real rival is an output-Fisher, magnitude-aware restore (WarpQuant-style column recovery, which as I recall is Fisher-selected). Massive-activation writers have very large output sensitivity, so Fisher would likely pick them on its own. If it does, a K1 win changes no allocation. That Fisher arm is the one that decides the value, and it is missing.
- **The gap may not exist.** If 3-bit GPTQ barely hurts retrieval on Qwen3.5-2B, the base-to-reference gap will be under 10 pp. In that case K1 cannot decide anything.

**Contribution if it wins:** "In gated GDN hybrids, the bytes that buy retrieval under weight rounding are the few spike-writing tensors before each attention layer, and output-Fisher allocation does not find them." This is only non-incremental if K1 beats an equal-byte Fisher restore. If it only beats W_q/W_k and random out_proj, it reads as "super weights, for hybrids."

**Verdict: PARK (class moderate).** It needs two facts from data:
1. E-0058's excess wrong-record rate for weight-only quantization on Qwen3.5-2B, which must give a gap of at least 10 pp.
2. The measured spike magnitude in Qwen3.5-2B, given that its attention is gated.

If it is revived, the rival must be replaced by an equal-byte output-Fisher restore.

## K3: is it cheaper per byte to preserve the reader's query or the stored records?

**Nearest published results**
- **Zeng et al. (arXiv:2611.01909).** They already crossed reader queries with keys. The candidate itself says query transplantation alone would repeat that result.
- **WarpQuant.** Hadamard rotation plus 3-bit GPTQ, with weak columns recovered in BF16 by output-Fisher. I found only a model card, no paper.

**Nearest internal records**
- C-0149 (hypothesized; E-0058 running): producer-weight restore versus K-cache upgrade on wrong records.
- C-0145 parked; G-0164.
- G-0167 and G-0168 (Transformer): targeted key restores recover at most 26%.

**Case against**
- **The cheap rival wins by construction.** The endpoint is exact match on fresh records drawn from the same synthetic generator as the calibration lookups. The "intact calibration exact match" selector is a direct, unbiased estimate of that endpoint. The query-substitution score measures only part of the same quantity and is noisier. The win rule requires beating both WarpQuant and that selector, so it can only pass through noise. This can be settled now by derivation, without new data.
- **It only selects among packs.** It picks between a few pre-made packs that include WarpQuant's own. Its gain is capped by how different those packs are, and it proposes no allocation method of its own.
- **Feasibility is open.** The paired discordance is unmeasured. G-0164 suggests hybrids give few wrong records. The proposed mechanism adds nothing beyond a decomposition of calibration exact match (`wording-only`). The query-versus-KV crossing is a sibling of C-0149's estimand.

**Contribution if it wins:** "On synthetic key lookup, a query-substitution score picks a better pack than output-Fisher." That is narrow and incremental.

**Verdict: REJECT (class incremental).** The one part worth keeping is the reader-query term that C-0149 never tested. It could be added as an arm of E-0058 if E-0058 finds excess wrong records.

```gate
gate:
- {id: "K1", verdict: PARK, class: moderate, pattern: "strawman-rival", parent: "", nearest: "arXiv:2608.12149 (write-sink-cancel; output gates strongly attenuate MA; spike-plateau connection +1.1-12.6% retrieval); Super Weight arXiv:2411.07191 (cited from memory); C-0148 refuted / G-0168; G-0164; E-0058 running", reason: "Super Weight already shows that weights writing massive activations must be kept precise; the hybrid-specific new prediction is that pre-attention position matters for retrieval. The rivals tested are weak: W_q/W_k is already undercut internally (G-0168) and random out_proj is a null. The deciding rival is an equal-byte output-Fisher restore, which likely selects the spike writers on its own. Missing data: (1) E-0058's weight-only excess wrong-record rate on Qwen3.5-2B must give a base-to-ref gap of at least 10 pp; (2) the spike magnitude must survive Qwen3.5's gated attention. If revived, replace the W_q/W_k rival with an equal-byte Fisher restore.", contribution: "In gated GDN hybrids, the bytes that buy retrieval under weight rounding are the few spike-writing tensors before each attention layer, which output-Fisher allocation does not find (valid only if it beats Fisher at equal bytes)."}
- {id: "K3", verdict: REJECT, class: incremental, pattern: "wording-only", parent: "", nearest: "Zeng et al. arXiv:2611.01909 (query x key crossing done); WarpQuant model card (Hadamard + block-GPTQ INT3 + output-Fisher BF16 column recovery); C-0149 / E-0058; G-0164; G-0167", reason: "The endpoint is fresh records from the same synthetic generator as calibration, so the cheap intact-calibration exact-match selector directly estimates the estimand; the query-substitution score is a noisier part of it and can beat it only by noise, which the win rule requires. It only picks among a few packs that include WarpQuant's own, so its gain is capped by pack diversity and no allocation method follows. Discordance is unmeasured and G-0164 suggests few wrong records. The reader-query term C-0149 did not test can be added as an arm of E-0058 if E-0058 finds excess wrong records.", contribution: "On synthetic key lookup, a query-substitution score picks a better equal-byte pack than output-Fisher (narrow; the in-distribution calibration exact-match selector predicts the same thing)."}
```

Sources:
- [arXiv:2608.12149 abstract](https://arxiv.org/abs/2608.12149) · [PDF](https://arxiv.org/pdf/2608.12149)
- [WarpQuant Qwen3.5-4B model card](https://friendli.ai/models/HarimxChoi/WarpQuant-Qwen3.5-4B-R16E4V4)
- [Gated Attention for LLMs (arXiv:2505.06708)](https://arxiv.org/pdf/2505.06708)

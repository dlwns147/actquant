**K1 — PARK, strong.** The question worth keeping is whether recurrent state relays an early attention-read error into later KV rows strongly enough that the damage survives a switch to KV4. The broader claim that quantized reads change later writes already has experimental support. KVarN §3.2 computes later hidden states against previously quantized blocks of a fixed sequence. Figure 5 shows a growing difference between static and incremental evaluation on dense Qwen3-4B. The closest hybrid paper also explicitly describes attention-to-GDN and GDN-to-attention propagation. Its small joint-loss interaction does not imply \(H\approx0\). A KV perturbation can propagate through an accurately stored recurrent state even when the extra loss from quantizing both memories is additive. [KVarN §§3.2–3.4, Fig. 5](https://arxiv.org/html/2606.03458v1#S3.SS2) · [Joint KV-cache and recurrent-state quantization §§4.2, 7.1](https://arxiv.org/html/2611.38968v1#S4.SS2)

The decisive comparison holds token history and boundary encoding fixed and changes which recurrent state was available **while the KV rows were being written**. E-0069 established the return leg on 2B: replacing rows written during a layer-0 state perturbation removed 66% of its subsequent loss. It did not establish that ordinary KV2 reads initiate that chain on 4B. The proposed dense comparison cannot identify the relay by itself, since it changes the model as well as the architecture. A precise small \(H\) would rule out substantial *net* inherited loss on these traces. With cancellation between row and state effects, it would leave their separate allocation an open question.

The missing fact is whether the 8K handoff produces enough paired loss to distinguish the proposed effects. At the candidate’s minimum denominator of .020 nats, \(H=.30\) gives a numerator of .006 nats. Its margin over the .15 decision boundary is only .003 nats. E-0049’s roughly .0012-nat half-width was for a different state-codec contrast on 2K traces. It supplies neither the covariance of this numerator and denominator nor the precision of the state-replacement contrast. A short paired feasibility measurement can decide whether to spend the long-generation budget.

**K2 — PARK, moderate.** The crossed accuracy comparison is still open. On identical KV2-generated text, can a two-bit archive of vectors produced under KV4 reads yield more correct answers than a four-bit archive of vectors produced under KV2 reads? A positive answer would reverse the preference predicted by direct storage-error dominance. KVarN gives a reason to expect inherited error, while the fixed-prefix transplant study gives a reason to demand an accuracy endpoint: 166 of 200 BF16 suffixes changed with cache construction, yet net accuracy moved only one point. That study transplanted whole caches. It did not cross vector provenance with encoding width. [KVarN Fig. 5](https://arxiv.org/html/2606.03458v1#S3.SS4) · [Stage-Replay Divergence §§3.4–3.5 and results](https://arxiv.org/html/2607.28495v1)

The strongest objection is the use of E-0077’s **27.4-point gap** to motivate a **10-point reversal**. E-0077 selected 62 problems still open in *both* native runs, each with its own text, memories and subsequent precision. K2 selects on the KV2 run alone, gives both continuations that run’s text and recurrent state, and writes all future rows at KV2. The published internal count therefore establishes neither K2’s eligible count nor a recoverable accuracy gap at its boundary. At 96 pairs and 25% discordance, the approximate half-width is 9.8 points. An effect at the proposed threshold would only just separate from zero. The fact to price is the attainable paired precision on the actual KV2-only population within 64 GPU-hours.

K2 overlaps K1, but a merger into an existing claim would overstate the record. K1’s \(H\) can be large because damage resides in the boundary recurrent state. K2 gives every arm the same recurrent state and asks whether the *archive alone* reverses a final-answer ranking. C-0159’s completed experiment measured a native-policy survivor gap. A win for K2 would justify scoring incrementally produced archives on those survivors. A precise loss would remove the case for that scoring change at the proposed ten-point scale. Neither result, by itself, establishes a matched-memory allocation win.

```gate
gate:
  - id: K1
    verdict: PARK
    class: strong
    pattern: "strawman-rival"
    parent: ""
    missing: "Attainable joint precision of the 8K inherited-loss and state-replacement contrasts. Inventory stored KV4 traces reaching 10K, then replay a small paired subset at 8K with the same boundary encoding and state controls. Project trace-level uncertainty at the available count. Advance if the full excess reaches .020 nats and the projected intervals distinguish H=.30 from .15 and a half-removal from a quarter-removal. Otherwise stop this handoff test."
    searched: "2026-12-10. Searched hybrid KV and recurrent-state quantization, KVarN pseudo-decode, local versus propagated cache error, inherited KV error under teacher forcing, fixed-prefix cache swaps and historical restoration. Checked internal claims, outcomes, literature and graveyard under state release, historical rows, replay, propagated error and progressive precision."
    nearest: "arXiv:2606.03458 §§3.2–3.4, Fig. 5; arXiv:2611.38968 §§4.2, 7.1; C-0154 hypothesized, E-0069 feasibility done, E-0070 running. G-0028/G-0030 closed for propagated-error allocation scores."
    shown: "Dense pseudo-decode already exposes accumulated KIVI error. The joint hybrid account allows cross-memory propagation. E-0069 shows that KV rows carry a transient state-origin perturbation. The closed score studies tested allocation rankings, not a state overwrite during row formation."
    open: "On identical 4B reasoning text, does pre-handoff KV2 damage retained under four-bit row encoding account for at least .30 of full excess NLL at 8K, and does supplying clean recurrent state during row formation remove at least half the inherited-row effect?"
    reason: "The state overwrite could distinguish a recurrent relay from ordinary dense KV propagation. The hybrid paper supplies no numerical H≈0 prediction. A small net H limits the history account on these units, and opposing row and state effects can still cancel."
    contribution: "A persistent loss that disappears when recurrent state is kept clean during row formation would identify where an early KV precision choice changes the value of later cache entries."

  - id: K2
    verdict: PARK
    class: moderate
    pattern: ""
    parent: ""
    missing: "Attainable 95% half-width of the crossed accuracy difference within 64 GPU-hours. Count stored KV2 prefixes open at 8K and time and score a small paired crossed continuation sample to estimate affordable pairs and discordance. Advance if the projected half-width is below ten points. Otherwise retire the proposed ten-point test at this budget."
    searched: "2026-12-10. Searched KV-cache quantization read/write crossover, cache construction versus storage precision, fixed-prefix incremental replay, bidirectional cache transplantation, historical restoration and progressive KV quantization. Checked internal claims, outcomes, literature and graveyard under progressive precision, survivor, inherited rows, handoff and replay."
    nearest: "arXiv:2606.03458 §3.2 and Fig. 5; arXiv:2607.28495 §§3.4–3.5 and whole-cache transplant experiment; C-0159 hypothesized, E-0077 done, E-0078 has no recorded result; C-0154/E-0069 feasibility done."
    shown: "KVarN establishes dynamic error in dense attention. Whole-cache transplantation establishes construction-dependent suffixes. E-0077 gives a +.274 native-policy accuracy gap on 62 joint survivors. None measures the directional final-answer effect of crossing pre-rounding vector provenance with archive width."
    open: "Among KV2 prefixes open at 8K, with recurrent state, convolution state and future write precision held fixed, does KV4-read/KV2-archive beat KV2-read/KV4-archive by at least ten percentage points in completed correct answers by 16K?"
    reason: "The sign can reverse a concrete archive preference. Its interpretation is conditional on KV2 text and boundary state. The native survivor gap gives no lower bound on this effect, and the assumed paired precision is marginal."
    contribution: "An accuracy reversal would show that preserving the vectors produced by better historical reads can matter more for completed reasoning answers than spending extra bits to encode vectors already distorted."
```

```searches
searches:
  - query: "HEAL numerical instability LLM inference inherited KV cache horizontal error teacher forcing local vertical KV decomposition"
    where: web
    purpose: "Check prior attribution of local and inherited error on fixed tokens."
    found:
      - {id: "arXiv:2606.21023", title: "Demystifying Numerical Instability in LLM Inference: Achieving Reproducible Inference for Mission-Critical Tasks with HEAL", relevance: partial, note: "Separates local numerical injection, vertical residual propagation and horizontal KV inheritance against an FP32 reference."}
  - query: "KV cache quantization direct propagated error historical restoration fixed history cache swap"
    where: web
    purpose: "Check whether historical restoration already crosses row provenance with storage precision."
    found:
      - {id: "arXiv:2611.30720", title: "Testing Quantized KV-Cache Maintenance: Encoding Layout and Historical Restoration", relevance: partial, note: "Tests restoration across flush and crop operations, including effects on historical rows and next-consumer logits."}
refs:
  - {id: "arXiv:2606.21023", title: "Demystifying Numerical Instability in LLM Inference: Achieving Reproducible Inference for Mission-Critical Tasks with HEAL", url: "https://arxiv.org/abs/2606.21023", checked_at: "2026-12-10"}
  - {id: "arXiv:2611.30720", title: "Testing Quantized KV-Cache Maintenance: Encoding Layout and Historical Restoration", url: "https://arxiv.org/abs/2611.30720", checked_at: "2026-12-10"}
papers:
  - {id: "arXiv:2606.21023", result: "Teacher-forced tensor comparisons distinguish inherited prefix-KV error from local and vertical numerical error.", endpoint: "Tensor error and inference reproducibility.", open: "The GDN-mediated share of a KV2 perturbation and the directional crossed-archive accuracy effect."}
  - {id: "arXiv:2611.30720", result: "Flush–crop paths can alter historical KV and next logits even when current-prefix checks pass.", endpoint: "Historical tensor restoration and next-consumer agreement.", open: "Whether changing how pre-rounding rows were produced reverses a two-bit versus four-bit final-answer ranking."}
```
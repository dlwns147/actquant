**K2: REJECT, class incremental.** The exact question is unpublished. But the only multi-restore task evidence confines a large effect to a codec already beaten, and the test as built would not identify the mechanism.

**Case against**

1. **A win could not change the current best method (`peripheral`).**
   - WEAVE (arXiv:2611.36893, Table 1, §4.1, App. A.3) restores chained lossy checkpoints 39–157 times per trajectory and scores the final task. Any KV write-through in that path is already in its scores. The paper does not state whether post-restore KV is kept, and says only that full-attention KV management is unchanged in serving (§3.3).
   - On Qwen3.5-35B-A3B, WEAVE scores 33.84 at 4.26x, native 34.10, and per-column INT4 23.70 at 3.43x. INT4 is worse on both quality and bytes.
   - A write-through allocator at matched bytes therefore has about 0.3 points to recover there, and 0.7 on Kimi-Linear (28.66 vs 27.98).
   - The candidate narrows itself to INT4 for this reason. The follow-up compares with GGA and readout-error ranking, not with WEAVE or PrefixChain.

2. **The theorem rival is a strawman.**
   - Lemma 3.1 of arXiv:2612.07603 bounds state error given identical inputs after the restore. The paper extends this to upper recurrent layers and says nothing about attention KV.
   - Append-only KV written from perturbed inputs keeps its error by definition, so a nonzero KV-carried loss contradicts no stated claim.
   - The live rival is that the KV-carried loss exists, saturates after a few restores, and is small next to the last restore. The win rows do not test saturation.

3. **The trend row barely discriminates.** Exact state at h=0 is the reference run, so its excess is zero by construction. Any harm at h=1, 4 or 15 gives a positive slope, including harm that is flat from h=1 on. "Damage grows with the number of restores" could pass on saturating data.

4. **The 0.5 share threshold is borrowed from a different quantity.**
   - E-0069's 0.66 and 0.56 are shares of the [256,1024) tail, which excludes the period when state error is live. They follow layer-0 4-bit error sustained until release.
   - K2's denominator includes a fresh all-layer restore and scores all of turn 16, starting with those excluded tokens.
   - The share also depends on the arbitrary turn length: longer turns dilute the live-state term and raise it. Neither 0.5 nor 0.25 marks a mechanism boundary.

5. **The mechanism belongs to C-0154.** E-0070 is running on it. The new terms are the dose curve and the resting-checkpoint setting. C-0154 tested neither, so this is not a MERGE, but they carry the same mechanism into a new setting.

**Contribution, as I would write it**
- **If it wins:** "With plain INT4 recurrent-state checkpoints, part of the multi-turn loss in a hybrid sits in attention KV written after restores." A reviewer would answer: use WEAVE.
- **If it loses:** single-restore tests suffice for a codec nobody should choose.

**What would reopen it:** at WEAVE- or PrefixChain-level bytes and quality, a task loss that exact state cannot repair and exact post-restore KV can. Kimi-Linear INT8 (25.40 vs 28.66) is the better lead.

```gate
gate:
- {id: "K2", verdict: REJECT, class: incremental, pattern: "peripheral; strawman-rival", parent: "C-0154 (E-0069 done, E-0070 running): mechanism parent only; restore dose and resting checkpoints not tested there", missing: "", searched: "2026-12-09; 'hybrid linear attention prefix cache lossy recurrent state checkpoint repeated restore error accumulation attention KV contaminated multi-turn'; 'hybrid LLM recurrent state error persists through attention KV cache written after approximate restore'; 'quantized recurrent state perturbation persists in KV cache, transient state error becomes permanent through full-attention layers'; opened 2612.07603, 2611.36893, 2611.40264, 2608.30310, 2608.30386, 2609.33477, 2608.11231; grep C-0154, E-0069, E-0070, C-0145, post-restore, write-through", nearest: "arXiv:2611.36893 Table 1, sec 4.1, App. A.3 (chained restores, 39-157 per trajectory, final task score); arXiv:2612.07603 Lemma 3.1 + appendix (no attention layers), 153 turns; internal C-0154 hypothesized, E-0069 done (feasibility), E-0070 running; G-0164 and its C-0145 revival are wrong-record claims, not this one", shown: "WEAVE: after chained lossy restores Qwen3.5-35B-A3B scores 33.84 vs 34.10 native at 4.26x, per-column INT4 23.70 at 3.43x, so a large loss is confined to a dominated codec there. E-0069: on 2B a layer-0 4-bit error leaves a tail carried largely by attention KV rows (0.66 / 0.56 of the [256,1024) tail); layers 1-2 and 20 leave none.", open: "No source found measures loss against restore count with exact state, or separates post-restore KV rows from the state; WEAVE does not state whether its quality runs reuse post-restore KV.", reason: "Open but peripheral: near-lossless checkpoint codecs already survive about 96 chained restores, leaving a write-through allocator about 0.3-0.7 points. Lemma 3.1 makes no claim about attention KV; the h trend is anchored at zero by construction and passes on saturating damage; the 0.5 share comes from a tail that excludes the live-state window K2's denominator includes.", contribution: "If it wins: with plain INT4 recurrent-state checkpoints, part of a hybrid's multi-turn loss sits in attention KV written after restores; incremental, because better codecs already avoid most of the loss."}
```

```searches
searches:
- {query: "hybrid linear attention prefix cache lossy recurrent state checkpoint repeated restore error accumulation attention KV contaminated multi-turn quantization", where: "web / arXiv", found: ["arXiv:2611.36893", "arXiv:2608.30310", "arXiv:2608.30386", "arXiv:2609.33477", "arXiv:2610.41508"], conclusion: "no paper found that isolates KV rows written after a lossy restore", date: "2026-12-09"}
- {query: "hybrid LLM recurrent state error persists through attention KV cache written after approximate restore, error compounding over turns", where: "web / arXiv / GitHub issues", found: ["arXiv:2608.11231", "arXiv:2611.38968"], conclusion: "llama.cpp reports of multi-turn drift point to restore bugs, not approximation error", date: "2026-12-09"}
- {query: "quantized recurrent state perturbation persists in KV cache, transient state error becomes permanent through full-attention layers, contraction analysis", where: "web / arXiv", found: ["arXiv:2611.38968", "arXiv:2609.39185", "arXiv:2608.27513", "arXiv:2609.38169"], conclusion: "no formal result on state error becoming permanent through attention KV found", date: "2026-12-09"}
refs:
- {id: "arXiv:2608.30310", title: "Tail-Replay: Escaping the Curse of Linear Attention in Prefix Caching for Hybrid LLMs", url: "https://arxiv.org/html/2608.30310v1"}
- {id: "arXiv:2609.33477", title: "Just Let Linear States Forget the Distant Past: Prefix Caching via Suffix Replay for Hybrid LLMs", url: "https://arxiv.org/html/2609.33477"}
- {id: "arXiv:2608.11231", title: "LinearKV: One Cached State Suffices for Position-Independent Caching in Hybrid LLMs", url: "https://arxiv.org/html/2608.11231"}
papers:
- {id: "arXiv:2608.30310", result: "one-shot restores only; OLMo-Hybrid-7B qasper@16K .394 full prefill vs .308 at r=5%", endpoint: "LongBench / RULER", open: "repeated restores; KV written under the reconstructed state"}
- {id: "arXiv:2609.33477", result: "Qwen3.5-4B, k=128: 100% LongBench QA and 99.7% RULER relative to full; one reconstruction per sample, retained KV exact", endpoint: "LongBench / RULER", open: "error over hits; KV written after reconstruction"}
- {id: "arXiv:2608.11231", result: "constructed-state relative error about 0.01 at layer 0, below 1 at every GDN layer, about 2x the state norm at Granite layer 32", endpoint: "per-layer state error", open: "effect on attention KV; repeated reuse"}
```

Sources: [WEAVE](https://arxiv.org/html/2611.36893) · [Run Exact, Rest Compressed](https://arxiv.org/html/2612.07603) · [PrefixChain](https://arxiv.org/html/2611.40264) · [Tail-Replay](https://arxiv.org/html/2608.30310v1) · [DASC](https://arxiv.org/html/2608.30386) · [Suffix Replay](https://arxiv.org/html/2609.33477) · [LinearKV](https://arxiv.org/html/2608.11231) · [HiState](https://arxiv.org/pdf/2610.41508) · [Joint KV/state quantization](https://arxiv.org/pdf/2611.38968) · [Low-discrepancy dither](https://arxiv.org/html/2609.39185v1) · [DAMP](https://arxiv.org/pdf/2608.27513) · [STEPQuant](https://arxiv.org/pdf/2609.38169) · [llama.cpp #21681](https://github.com/ggml-org/llama.cpp/issues/21681)

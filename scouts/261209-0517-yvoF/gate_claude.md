# Gate review: K1, "Does the precision needed to retrieve a value depend on which key it belongs to?"

**Verdict: REJECT, class incremental.** It is mainly a measurement question with a weak rival, and its decision step can absorb a bad result.

**What I read:** `CHARTER.md`, `process/theses.md`, `candidates.md`, and searches of `experiments/index.md` and `knowledge/claims_index.md`. `HISTORY.md` is not in this folder, so I could not start from it. I checked the two cited arXiv papers through their abstracts only, so the exact passages the candidate cites (§4.3, §§2.1–2.2) are unchecked.

## Nearest published and internal results

- **arXiv:2612.01267** ("How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?"). The abstract says the recurrent layers "carry context via local shifts and recurrent state transport to assemble target keys", and global attention does the matching. So the input activation at a record position already carries which key it belongs to. The candidate's own first pass says so: "the broad claim that GDN layers can bind context into source keys is already answered."
- **arXiv:2611.01909** ("Who Asks, Who Answers"). An early Encode block "preserves token identity", and a later Address chain builds the query. This is the source of the token-local rival.
- **Internal:**
  - E-0059 (done, feasibility only): restoring the Fisher-selected rows recovers 0.86 of the 21-point gap.
  - C-0150 (parked): spike-writer restore vs equal-byte Fisher restore.
  - C-0149 (hypothesized): producer-weight restore vs K-cache upgrade.
  - C-0145 (parked) and G-0164.
  - G-0167 and G-0168: byte-matched targeted restores on the key side recovered little, or tied the cache restore.
  - None of these tests whether a weight correction transfers across bindings, so this is not a MERGE.

## The case against it

1. **The answer is mostly fixed by derivation, before any generation.** The donor correction is (W_restored − W3)x, which is linear in x. Whether the two donors differ is therefore just whether x at the value position differs between bindings.
   - If the Fisher rows sit in the token-preserving Encode layers, x is nearly the same in both donors. The two corrections then match by construction and the rival "wins" mechanically.
   - If the rows sit after the recurrent layers that carry context, x differs and binding "wins". 2612.01267 already predicts that.
   - The cosine between the two donor corrections at each site, together with the layer distribution of the frozen Fisher mask, can be computed in a forward pass. That number decides most of the outcome. The 24–56 GPU-hour generation run would mainly re-measure it in accuracy units (`measurement-only`).
2. **Weak rival (`strawman-rival`).** No published allocator calibrates on isolated token identities. GPTQ-style Hessians, answer-token Fisher and HybridQuant all calibrate on activations taken in context. "Binding-aware calibration" would just mean calibrating on prompts with competing records. That is a choice of calibration data (`knob`), not a new metric or method. Answer-token Fisher on multi-key prompts already does it.
3. **Both outcomes lead to the same action (`cannot-fail`).** In every branch, the allocation is decided by the later prospective 4B test against answer-token Fisher and HybridQuant, not by this contrast.
   - If binding wins, the advice is to keep calibrating in context, which is the status quo.
   - If the two corrections are equivalent, the rows are token-local. That fits Encode preserving token identity, which is already published, and changes no allocation.
   - The control gate also absorbs an adverse result. Host-own correction at value positions only may well fail to beat W3: Fisher restoration acts at every position, and value tokens are a tiny fraction of 16K tokens. In that case the design declares "uninformative" rather than losing. The branch "drop value-position repair" is the likely result and gives no method.
4. **Decidability.** Only the items Fisher can rescue carry signal, about 0.86 × 21 ≈ 18% of hosts, or roughly 90 of 512. A 5-point effect needs about 28% of those to flip between donors, and only if the host-own control passes. Both are unknown, so the precision claim depends on facts the records cannot supply. I did not grade it on feasibility, because the question already fails on value.

## Contribution sentence I can write

"In Qwen3.5-2B, the quantization correction Fisher restores at record positions depends (or does not depend) on the record's key." A main-venue reviewer would call that an interpretability footnote to 2612.01267. It does not change how W, KV and state bits are allocated in hybrid models. Pursuing it is better spent on a direct prospective allocation test (C-0149, or reviving C-0150) against HybridQuant at matched resident bytes.

```gate
gate:
- {id: "K1", verdict: REJECT, class: incremental, pattern: "measurement-only; strawman-rival; cannot-fail", parent: "", nearest: "arXiv:2612.01267 (abstract: recurrent layers assemble target keys from context); arXiv:2611.01909 (Encode block preserves token identity); E-0059, C-0149, C-0150, G-0167, G-0168", reason: "The donor contrast is (W_r-W3)x, linear in x, so it reduces to whether x at value positions carries the key. 2612.01267 already establishes that it does after the context-carrying recurrent layers, and 2611.01909 that early Encode is token-preserving. The outcome is fixed mostly by where the frozen Fisher mask sits, which a cheap per-site correction cosine reads without generation. No allocator calibrates on isolated tokens, so 'binding-aware calibration' is a calibration-data knob that answer-token Fisher on multi-key prompts already uses. Every branch defers the allocation decision to the later prospective test, and the value-position-only control can absorb an adverse result as 'uninformative'.", contribution: "Shows whether the weight correction Fisher restores at record positions in a hybrid model depends on the record's key binding; a mechanism footnote to 2612.01267 that changes no W/KV/state allocation."}
```

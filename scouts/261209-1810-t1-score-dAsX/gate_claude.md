# Value gate: batch 261209-1810-t1-score-dAsX (1 candidate)

## K3: Does a degraded KV cache make the model fall back to the answer stored in its weights?

**Novelty.** I found no published test of whether KV-cache quantization or eviction pushes a model toward its own closed-book answer when the passage disagrees with it. The intersection looks open in the literature.
- **ACL:2026.groundlm-1.38 (arXiv:2608.30996).** The abstract reports that INT4 offline KV lowers faithfulness, that over 90% of flips are negative, and that losses occur even when the answer stays correct. It gives no closed-book reference and does not break down the flips by error type. I could not read the PDF's analysis section because the fetch returned an unreadable byte stream.
- **arXiv:2606.05698, EMNLP 2026.** It covers eviction only. A document-LoRA "decoding-time parametric memory" adds 13–21 ROUGE-L once no document KV remains. That shows parametric memory takes over when the cache is removed, but it does not test conflicting passages or quantization.
- **DOI:10.1007/s10791-026-10580-5 (PRISM).** Under weight quantization, following a conflicting passage held up while closed-book accuracy fell from 1.00 to 0.88.
- **ACL:2026.groundlm-1.16.** Under weight quantization, lost faithful answers went off target. Answers did not drift toward the original answer.

Internally, no claim or experiment tests context-versus-prior conflict. The nearest record is G-0064, "Counterfactual-response fidelity," which was killed: across configurations its correlation with ln J was .98–.99, and it "identified the higher-precision side even when the task preferred the other."

**The case against it:**
1. **It does not move T-1.** The candidate says itself that "even a positive D … earns no allocation claim by itself." T-1 asks for a score that reflects each benchmark. On KILT NQ / HotpotQA, the passage and the model's prior usually agree, so falling back to the prior mostly gives the right answer and cannot reorder allocations on the benchmark. The deployment value it claims ("will still follow a corrected passage") is a new endpoint, not the T-1 benchmarks. For this thesis it is `peripheral` and `measurement-only`.
2. **The downstream score fails in a known way.** The later substitution score ranks allocations by how often the answer follows the substituted passage. That is a context-sensitivity score, and it will mostly reward more KV bits. G-0064 died for exactly this reason: it tracked overall fidelity J (correlation .98–.99) and picked the higher-precision side. The candidate does not address G-0064.
3. **The test probably cannot decide.**
   - At 128 questions the projected half-width is ±0.087.
   - At KV settings that fit the deployment caps, the 8B model will still mostly follow an explicit 16K substitution. PRISM saw conflict-following hold up even under 2-bit weights, and groundlm-1.38 reports only a modest INT4 accuracy loss.
   - Only part of the extra wrong answers will be the model's own prior. D also needs those answers to switch between a and b with the weight plan.
   - From those figures, I expect D to be a few hundredths. An interval crossing zero, which the candidate labels "unresolved," is the likely outcome.
4. **Eligible questions will be scarce and skewed.** Two deployable AWQ plans on Qwen3-8B rarely give different, stable, unambiguous closed-book answers. Where they differ, one answer is usually a low-confidence error, and those tend to fail the paraphrase check. The questions that survive are by construction the ones where the prior is fragile, and those carry little information about ordinary RAG.

**If it wins:** "Low-bit KV in RAG selectively brings back the weights' own answer against the passage." That is a reasonable faithfulness finding for RAG-compression readers, so the class is moderate. It does not give this project a score. **If it loses:** generic noise, which groundlm-1.16 already found for weights, and no change for T-1 either way.

Settling the eligible yield would not change the decision. A high yield still leads to an underpowered test of a result that is peripheral to T-1, so this is a REJECT rather than a PARK.

```gate
gate:
- {id: "K3", verdict: REJECT, class: moderate, pattern: "peripheral", parent: "", searched: "2026-12-09; 'KV cache quantization knowledge conflict parametric answer context faithfulness counterfactual passage'; 'KV cache compression shifts model toward parametric memory over context knowledge conflict 2026'; 'KV cache eviction quantization context-memory conflict ConFiQA counterfactual parametric answer rate'; internal grep closed-book|parametric|faithful|knowledge conflict|counterfactual|substitut over claims/graveyard/literature", nearest: "ACL:2026.groundlm-1.38 abstract (INT4 offline KV: >90% of faithfulness flips negative, incl. correct answers; no closed-book reference or error breakdown; PDF analysis not readable); arXiv:2606.05698 abstract (eviction only: parametric LoRA memory dominates once document KV is gone; no conflict test); DOI:10.1007/s10791-026-10580-5 (conflict-following holds under 2-bit weights); ACL:2026.groundlm-1.16 (weight-quant faithfulness losses go off target, not toward the original answer); internal G-0064 killed (counterfactual-response fidelity tracked ln J at .98-.99 and picked the higher-precision side)", shown: "Low-bit offline KV cuts RAG faithfulness; removing context entirely hands control to parametric memory; under weight quantization, passage-following holds up and lost answers are generic errors; internally, a context-sensitivity score collapses to total fidelity", open: "Whether quantized (not evicted) KV at deployment caps selectively brings back each weight plan's own closed-book answer (cross-plan interaction D > 0) on substituted passages. This is open, but even a win gives T-1 no score, and the downstream substitution score repeats G-0064's failure", reason: "No allocation claim follows from a win (stated by the candidate); KILT passages mostly agree with the prior, so fallback cannot reorder benchmark rankings; the substitution score likely reduces to 'more KV bits' (G-0064); expected D at deployment KV is a few hundredths vs a ±0.087 half-width, and eligible plan-disagreeing stable questions are rare and selected for fragile priors. Settling the yield would not change this, so REJECT, not PARK", contribution: "Low-bit KV caches in RAG make a model selectively return its own weight-stored answer against the passage: a faithfulness finding for RAG compression, not a benchmark-faithful allocation score."}
```

Sources:
- [Faithfulness Is Not Free (ACL groundlm 2026.38)](https://aclanthology.org/2026.groundlm-1.38/) / [arXiv:2608.30996](https://arxiv.org/pdf/2608.30996)
- [Rethinking LoRA Memory Through the Lens of KV Cache Compression, arXiv:2606.05698](https://arxiv.org/abs/2606.05698)
- [Cartridges++, arXiv:2609.35621](https://arxiv.org/pdf/2609.35621)
- [PIP-KAG / ParamMute, arXiv:2502.15543](https://arxiv.org/html/2502.15543v1)
- [What Is Seen Cannot Be Unseen, arXiv:2506.06485](https://arxiv.org/html/2506.06485v1)
- [MiKV / No Token Left Behind, arXiv:2402.18096](https://arxiv.org/html/2402.18096v1)
- [Alignment Collapse Under KV Cache Quantization, arXiv:2606.09864](https://arxiv.org/pdf/2606.09864)

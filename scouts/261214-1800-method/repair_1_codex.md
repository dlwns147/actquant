## K2

**title** — Rebuild the running recurrent state when KV growth forces a memory trade

**root_question** — At both 112 and 160 MB per request, can one bounded reconstruction of a compact GDN state improve 16K reasoning accuracy by more than 3 percentage points over the strongest sustained KV × state allocation at equal measured memory and serving cost?

**contribution** — The deployment decision is whether to spend bytes released by KV compression on temporary state reconstruction or keep spending them on persistent precision. PM-KVQ paired with a cap-sized mixed recurrent state makes the choice consequential. It can protect sensitive KV blocks throughout generation while avoiding a replay pause.

**source_type** — bridge (our observation x a paper's account)

**source** — E-0118 p5/p3 establishes the comparison floor. S20 scored 73.9% at 112 MB and S30 scored 83.1% at 160 MB on the 120-item MATH development panel. Dropping these rows would weaken the sustained-state comparator. E-0111 found a late state switch gained 0.4 points [−2.0, +2.8] over PK at 144.83 MB. That row distinguishes state reconstruction from a precision switch. Tail-Replay §3 supplies the reconstruction principle and the critical input difference. Its GDN groups receive saved full-attention output hidden states, whereas this candidate must regenerate its inputs from token IDs and the compressed KV it can afford. PM-KVQ §§3.2–3.4 supplies a stronger sustained rival with progressive shrinking, attention-block allocation and position-interpolated calibration. [Tail-Replay](https://arxiv.org/html/2608.30310v2) · [PM-KVQ](https://arxiv.org/html/2505.18610v2)

**first_pass** — Repairs stage-2 K2. The deployment decision, caps, endpoint and minimum useful gain are unchanged. The earlier comparison omitted full PM-KVQ and the strongest static KV × state pair. The revised verdict directly compares against both.

**thesis** — D1, hybrid frontier rows 1–2 and long-decode KV row 5. Test whether reconstructing the active recurrent state is worth the temporary memory and serving cost when both caches share a hard cap.

**hypothesis** — At the first sealed-block allocation that would force a KV demotion, evaluate a single byte-feasible exchange. Demote the smallest set of g128 KV blocks, in the locked schedule's order, that funds reconstruction. Replay the last 512 accepted tokens from their original positions, starting each GDN recurrence and short-convolution history at zero. The beginning of the window warms the convolution buffers. Recompute the hidden stream layer by layer from token embeddings. At each full-attention layer, read only retained, post-demotion KV at positions no later than the replayed query. Preserve the causal mask and use the normal attention code for queries. Save the recomputed convolution histories and the once-encoded recurrent states, then install both at the token boundary. The packed path must account for the old state until commit and every intermediate buffer. If the ledger or causal read preflight fails, the request follows the locked no-replay path and remains in the score.

For identical inputs, the contribution of an initial state error is propagated by the product of the suffix's gated transitions. FP32 updates also remove repeated low-bit writeback inside the window. Recomputed inputs can differ, so the test must establish whether the resulting state helps free generation. The alternative is to retain native attention-output hidden anchors and replay from them. That is the stronger test of whether input regeneration causes a failure, but the weaker deployment candidate because those anchors consume ongoing cache bytes. Use it as a diagnostic with its own byte ledger.

**rival** — Freeze one recipe per cap in each applicable family using disjoint non-verdict development data. Carry those family winners into the verdict:

1. The best static KIVI g128 KV × state pair, including the project grid and the feasible GGA+PW, FP32 and mixed-state choices.
2. Full PM-KVQ with its canonical state setting, and separately full PM-KVQ with the best cap-sized mixed state. Preserve block sensitivity, final-width allocation, progressive shrinking and position-interpolated calibration. Implement reciprocal query/key scaling in the attention path with W4 weights held fixed.
3. The best current PK allocation, including PK+FP32 and the S20/S30 combinations.
4. The exact no-reconstruction twin, with its freed workspace available to KV.
5. ReplaySSM and same-width stochastic rounding, each paired with the best eligible KV schedule under the same allowance.

The released PM-KVQ scripts and published rows can be used for fidelity checks without rerunning the paper's sweep. The published dense-model rows cannot supply Qwen3.5-4B paired outcomes or packed costs. Charge the hybrid port, cap-specific calibration, fidelity check and measured run separately. A missing port leaves the comparison incomplete. A measured hard-cap or service-envelope violation can make a recipe ineligible. Apply the same rule to every arm and preserve the 16K generation limit. [Official PM-KVQ implementation](https://github.com/thu-nics/PM-KVQ) · [ReplaySSM](https://arxiv.org/abs/2610.13778)

**estimand** — The minimum paired MATH exact-match gain across both caps and every eligible locked control. Score every assigned request, including those that end before the first demotion. Use the same prompts and seed assignments and treat the independent document as the sampling unit.

**poc** — Smoke one non-verdict request. Then run up to 64 independent, generated task-format requests per cap through the locked recipes to check three facts before spending verdict compute. Verify that the strongest sustained allocation still leaves recoverable accuracy headroom against W4 A0 on these development units. Verify that reconstruction fits the byte ledger and the predeclared serving latency envelope, including the actual inter-token gap at the transition. Measure packed throughput on the same RTX PRO 6000 workload and batch, with 6,000 generated tok/s required. Include requests that reach the demotion and a worst-case workspace request for the feasibility measurements. Establish PM-KVQ fidelity by reproducing the nearest published dense row within a prespecified replication tolerance, then check the hybrid attention codec and byte accounting. Reuse a verified replication artifact if available.

Before opening verdict scores, verify the fresh item count and estimate paired discordance against each locked comparator on the development panel. Use those measurements to fix the verdict sample and full cost. Report MATH and ZebraLogic separately and apply the charter's long-input guardrail on 64K HELMET/RULER-hard. The smallest decisive experiment is the shared paired verdict against the locked family recipes, with each recipe run once per item and cap.

**win_kill** — Ship reconstruction at both caps only if every simultaneous 95% lower bound exceeds +3 points, all charter guardrails pass, and the packed recipe meets the same hard caps, codec acceptance, throughput and serving-cost envelope as the sustained alternatives. Evaluate end-to-end GPU time at fixed load and the latency envelope including the transition gap. Charge build and selection costs to the recipe that incurs them.

In the gate's counterexample, reconstruction scores 80/89%, PK scores 74/83%, and eligible PM-KVQ with mixed state scores 81/90%. Suppose memory, latency, throughput and the guardrails all pass, and the +6-point PK contrast clears the accuracy threshold. The PM-KVQ contrast is −1 point at each cap, so the all-comparator accuracy clause fails. PM-KVQ supplies the sustained fallback at both caps if it is the strongest qualified option. The same rule blocks adoption if the cheaper no-reconstruction twin matches the reconstruction score. A superior static pair, PK, ReplaySSM or rounding recipe can block adoption on identical terms.

If a valid upper bound against a qualified control is below +3 at either cap, retire the two-cap adoption claim. Retire reconstruction at a particular cap only when the bound rules out the useful gain there. When the paired interval lies wholly within ±3 points, treat the recipes as practically tied and prefer the qualified recipe with lower measured cost, including a single sustained recipe that can serve both caps. Charge a two-recipe portfolio for supporting both. An interval crossing +3 leaves that cap unresolved and the incumbent in service. An unbuilt comparator, an uncertified item count or a failed packed qualification yields a feasibility result.

**secondary** — On common forced prefixes, compare token-ID reconstruction, reconstruction using saved native attention-output hidden anchors, and a full-prefix FP32-writeback diagnostic under the same retained-KV read contract. Read answer-token margins, termination-token margins, recovery persistence, output-length bins and unfinished responses. This distinguishes losses from regenerated inputs, the finite replay window and subsequent compression. None of these reads is a WIN clause.

**arithmetic** — Charge packed codes, scales, page metadata, convolution state, token IDs, shadow state, activations, dequantization scratch and copy overlap. In the planning case of eight total arms, two caps and 2,000 fresh documents per cap, the verdict is at most 524.3M generated tokens. Decode alone costs 24.3 GPU-h at 6,000 tok/s or 41.6 GPU-h at the recorded 3,500 tok/s low end for the existing state path. The 64-item feasibility slice costs at most 4.7 decode GPU-h at 1,000 tok/s before replay. Wall time for those two decode-only projections is about 12.2 hours and 2.4 hours respectively on two identical GPUs. Price the port, replay, prefill, calibration and guardrails from the smoke before committing to the 64 GPU-h experiment limit.

With seven controls at each of two caps, Bonferroni gives an approximate simultaneous half-width of \(2.91\sqrt{d/n}\), where \(d\) is paired discordance and \(n\) counts independent documents. At the **unverified planning value** \(d=0.20\), 2,000 documents give a 2.9-point half-width and require an observed gain of roughly 5.9 points to clear a +3-point WIN. Achieving a 2.5-point half-width at that discordance takes about 2,710 documents and 32.9 decode GPU-h at 6,000 tok/s for eight arms. Fresh eligible counts, measured discordance, packed hybrid PM-KVQ cost and reconstruction throughput are unverified. The recorded 3.5–3.8K state throughput is below qualification and cannot establish the throughput of this repair.

```repair
repair:
- id: "K2"
  answers:
  - "Missing PM-KVQ and strongest static pair → price and directly score both, including canonical- and mixed-state PM-KVQ, alongside the former controls."
  - "Published Tail-Replay assumes saved native hidden inputs → fix zero initial recurrence and convolution history, recompute queries from accepted token IDs, pin the compressed causal KV read contract, and test saved hidden anchors separately."
  - "A cheaper or third recipe could still deserve deployment → require superiority over every eligible locked control at both caps and apply the same cost and latency rules to the entire field."
  - "Unverified item count and discordance → certify fresh independent documents and pair-specific discordance before fixing the verdict, with simultaneous precision calculated across all contrasts."
  - "Current packed state path misses 6,000 tok/s and total cost is unknown → measure throughput, replay pause and peak bytes first, and charge the full comparator set and overhead before launching the verdict."
  changed: "A complete comparator contest and a fixed numerical replay contract. The original deployment decision and +3-point margin are unchanged."
  dropped: ""
```

```searches
searches:
- query: "PM-KVQ 2505.18610 released code Qwen3.5 Gated DeltaNet implementation mixed precision KV block position interpolation progressive December 14 2026"
  where: "Web → arXiv and official GitHub"
  hits: ["arXiv:2505.18610", "thu-nics/PM-KVQ"]
  open: "The released calibration and allocation scripts are available. A faithful, measured Qwen3.5-4B run at the two joint caps remains unverified."
- query: "FA output hidden states and independent replay initialization in arXiv:2608.30310v2 §3"
  where: "arXiv full text"
  hits: ["arXiv:2608.30310"]
  open: "The published replay consumes saved hidden states; it does not establish fidelity after regenerating inputs with the post-demotion KV ledger."
refs:
- {id: "arXiv:2505.18610", title: "PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs", url: "https://arxiv.org/html/2505.18610v2", checked: "2026-12-14"}
- {id: "thu-nics/PM-KVQ", title: "PM-KVQ official implementation", url: "https://github.com/thu-nics/PM-KVQ", checked: "2026-12-14"}
- {id: "arXiv:2608.30310", title: "Tail-Replay: Escaping the Curse of Linear Attention in Prefix Caching for Hybrid LLMs", url: "https://arxiv.org/html/2608.30310v2", checked: "2026-12-14"}
papers:
- {id: "arXiv:2505.18610", title: "PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs", date: "2025-05", result: "At a 2-bit target on DeepSeek-R1-Distill-LLaMA-70B, PM-KVQ achieved 64.79% versus KIVI's 51.88% on AIME-2024.", assumption: "Calibrates block sensitivity and reciprocal query/key scaling with position interpolation before progressive decoding.", endpoint: "Dense-model AIME pass@1 at batches 12 and 16.", open: "Joint packed KV and recurrent-state comparison on W4 Qwen3.5-4B.", contradicts: ""}
- {id: "arXiv:2608.30310", title: "Tail-Replay: Escaping the Curse of Linear Attention in Prefix Caching for Hybrid LLMs", date: "2026-08", result: "With a 5% replay suffix, Qwen3.5-4B retained 98.9% of full-prefill LongBench and 99.9% of RULER scores.", assumption: "Saves full-attention output hidden states and reconstructs each recurrent group independently from zero.", endpoint: "Cached-prefix long-input accuracy.", open: "The same reconstruction after low-bit KV demotion during free generation.", contradicts: ""}
```
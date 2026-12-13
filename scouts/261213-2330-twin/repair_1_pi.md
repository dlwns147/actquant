I've read the candidate, the objections and the charter, and I ran one search for the new component. Below is the repaired K2.

## K2
- title: Does a hybrid's recurrent state substitute for evicted decoded KV? A within-hybrid 2×2 (attention-evict × state-write-suppress) at matched bytes, then a method contest of a state-aware eviction score against SnapKV-D and GateSight
- **New question.** This replaces the cross-checkpoint b* comparison, so it is valued afresh and not as the old K2. The field decision stays the same: do hybrid decode-cache policies need a recipe of their own, or can they copy the dense recipe? The old rival was "b* is set by budget alone". The gates showed that rival is a strawman, because BreadthKV §5.2 already allows model-specific optima. The consequential rival is now "per-model low-bit read sensitivity plus the 2609.33093 account (KV carries all recall)". Under that rival, state writes of evicted tokens do not matter and the best hybrid recipe is plain per-model calibrated SnapKV-D.
- **Why the dense twin is ineligible.** Any cross-model contrast confounds the state with head_dim, attention-layer count, GQA ratio and training. Reusing published dense rows costs nothing but cannot isolate the state. Recreating a dense run costs about 8 GPU-h and still cannot isolate it. Only a within-hybrid intervention on the same weights, tokens and bytes cancels these differences. The dense twin is dropped from the primary contrast and kept only as a reference row, from E-0113 and the dense AWQ table, at no new cost.
- root_question: On Qwen3.5-4B, with the retained KV set fixed, does suppressing the GDN write of the evicted decoded tokens cost more accuracy than suppressing the write of an equal number of retained tokens? If it does, does a state-aware eviction score beat SnapKV-D and GateSight at matched bytes?
- contribution:
  - If the interaction is large, state substitution is real. It then supplies a mechanism-based eviction score that hybrid serving stacks (vLLM hybrid manager, GateSight, R-KV ports) can use in place of dense scores.
  - If the interaction is null, recurrence is retired as a reason to depart from per-model BreadthKV calibration on this scope. The incumbent ships unchanged.
- source_type: PI, repaired from the regate_1 objections
- source: BreadthKV 2610.05685 §5.2 and App. B; GateSight 2610.14754; 2612.00550 (retrieval concentrated in few attention layers); 2609.33093 (KV carries recall); E-0113 (hybrid b-curve) and E-0111 (paired-SD rows)
- thesis: D1 (G-31 b)
- **Objection requirements:**
  - Codex: a within-hybrid intervention on recurrent access, controlling generic competence, plus a decision on regret over the full grid.
  - Claude: matched bytes with the retained set identical, so the cross-model confound cancels.
  - Both gates: the low-bit sensitivity rival must not satisfy WIN. The arithmetic must be repaired: 4.8 pt half-width with a null-reachable KILL, and eligible n ≤ 556.
- **Mechanisms considered.**
  - **M-A, state substitution (kept).** Writes of evicted tokens remain in the GDN state, which substitutes for them. This predicts that suppressing those writes hurts selectively.
  - **M-B, state-aware allocation (weaker).** Spend bits on high-novelty tokens. This is weaker because it still needs the quantization axis, where the gate found the rival unfalsified. It is also confounded with M-A.
- hypothesis:
  - **M-A:** the loss from suppressing writes is larger on evicted tokens than on retained tokens.
  - **Rival R (KV carries all):** no interaction, because suppression costs the same wherever it is applied.
  - **Fragility rival (2612.00550):** attention layers are fragile, so suppression has a generic cost and the interaction is still zero.
- estimand: Item-clustered interaction I = (EW − E) − (W − A0), in accuracy points. A0 is the continuation with full KV and full state. E evicts attention only. W suppresses the write on retained tokens. EW evicts and suppresses.
- poc:
  - **Phase 0 (feasibility, about 2 GPU-h).** Measure the following before any arm runs.
    - The write mask is applied by setting beta to 0 for the masked positions in an HF/fla replay prefill.
    - With a null mask, the replay must reproduce A0 logits (max KL below 1e-3).
    - Throughput of the HF replay.
    - The number of eligible items. The existing hybrid count is n ≤ 556 before any dense intersection, and no dense intersection is needed now.
  - **Items.** MATH items where A0 is correct and the trace exceeds 8K tokens. Cut each trace at 50%, take the decoded prefix, and apply the arms with free continuation to 16K.
  - **Fixed settings.** b=16, so there is no quantization and the low-bit rival is removed. Fraction f=17.6% of the decoded prefix KV, the same retained set S in every arm. A 128-token fp16 window. One seed, with the paired SD read from E-0111 rows.
  - **Control for generic competence.** W is matched in count to the evicted set, so generic state damage cancels in the interaction.
  - **Method contest** (same items, same bytes):
    - SnapKV-D.
    - GateSight. The release is unverified. Using a released artifact costs a few GPU-h to run. Recreating it would cost an extra engineering week and would not be eligible without a release.
    - State-aware score **SA** = SnapKV-D importance × (1 − state-survival of the token). State survival is β_t·‖v_t − S k_t‖ propagated through the later decay gates ∏g, read free from the GDN forward. Evicting the tokens the state already holds best is the design that follows from M-A.
    - Per-model BreadthKV calibration. The recipe is the incumbent, and it is available from E-0113 at b ∈ {2,3,4,8,16}.
  - **Cost.** About 4 arms × 450 items × 11K tokens, roughly 20M tokens, plus replay. This is about 6–8 GPU-h, far below the 64 GPU-h cap.
- win_kill:
  - **Stage 1, decisive.** WIN (substitution): I ≥ +4 pt with a clustered 95% lower bound > 0. Only then run the contest.
  - **Stage 1 KILL.** The 95% interval of I lies inside [−4, +4]. Substitution is retired, and calibrated SnapKV-D ships unchanged.
  - **Stage 1 inconclusive.** The interval crosses ±4. This is the pre-registered outcome when n ≈ 450 and the paired SD is about 0.6, giving a half-width of about 5.5 pt. The projection comes from E-0111 rows and is recomputed after Phase 0. If the recomputed half-width exceeds 6 pt, the question is dropped on precision. Reviving it would take n ≥ 700 items, which needs a pool beyond the held-out 556.
  - **Stage 2 contest (run only after a stage 1 WIN).** SA must beat the best of SnapKV-D, GateSight and calibrated BreadthKV by ≥ +3 pt at matched bytes, with a lower bound > 0.
    - SA ships if it wins that contest.
    - If SA ties, the cheapest qualified recipe ships. That is calibrated SnapKV-D, which is cheaper than SA and GateSight.
    - If one recipe serves both b=16 and the low-bit settings, it takes precedence.
    - An interval crossing +3 means the incumbent stays and the result is reported as inconclusive.
  - **Counterexample test.** The strongest case in which R is true and WIN still fires is that suppression selectively corrupts later reads of the evicted positions, which would fire I without substitution. The pre-registered check is the W arm, which suppresses writes on retained tokens. If W costs as much as EW − E, I ≈ 0 and WIN cannot fire. If instead the generic cost sits only on S, the first stage cannot separate the two. A random set S′ of matched count with a swapped retained role then replaces W, which is a design change to make before running.

```repair
repair:
- {id: "K2", answers: ["Codex: model-specific low-bit sensitivity rival satisfies WIN -> b=16, no quantization, same weights and retained set; the dense twin is dropped as ineligible and kept only as a reference row", "Codex: within-hybrid intervention on recurrent access with a competence control -> 2x2 (evict x suppress-write) with W matched in count so generic state damage cancels", "Codex: full-grid regret decision -> stage 2 contest against calibrated BreadthKV over b in {2,3,4,8,16} with the recipe each outcome selects", "Claude: strawman rival M1 -> consequential rival is per-model calibration plus KV-carries-all (2609.33093)", "Claude: 3-bit arm barely evicts -> b=16 pure eviction at f=17.6%, so no precision-count confound", "Claude/Codex: 4.8 pt half-width, KILL unreachable -> clustered SD from E-0111 rows, n<=556 stated, inconclusive and drop-on-precision (>6 pt) branches pre-registered", "Claude: nobody copies b* -> decision is now which eviction recipe ships, tested as a method contest"], changed: "New question: within-hybrid write-suppression 2x2 interaction (stage 1), then state-aware eviction score SA vs SnapKV-D, GateSight and calibrated BreadthKV at matched bytes (stage 2); the substitution cause is a secondary read", dropped: ""}
```

```searches
- {date: "2026-12-13", query: "hybrid Gated DeltaNet KV eviction state-aware token importance delta rule residual write suppression Qwen3.5", mode: standard, result: "no state-aware eviction or write-suppression method found; found 2611.07605 (gating mechanism of KV eviction, snippet only, not read) and Gated DeltaNet-2 split erase/write gates (background); GateSight release not verified"}
```

Phase 0 has not run, and the GateSight release is unverified. The 5.5 pt half-width is a projection from E-0111 paired-SD rows, not a measured value.

Sources: [The Gating Mechanism of KV Cache Eviction](https://arxiv.org/pdf/2611.07605)

# Codex: GO
```text
VERDICT: GO — Whether recurrent-state precision changes the ranking of old KV blocks enough to improve fixed-memory generation remains open, size unknown.

The proposed test
1. At decode time, measure future loss from lowering one historical KV block, holding the prefix fixed.
2. Repeat with coarser recurrent state. The difference measures interaction. A positive difference is consistent with substitution, although altered queries can also cause it.
3. Predict these costs causally and demote blocks under a fixed total byte budget as generation grows.
4. Test whether conditioning improves allocation over unconditional sensitivity, attention-weighted distortion and age.

Closest full texts

[Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/html/2611.38968v1), Nov 2026, §7.1 Fig. 6. “The interaction is therefore real but small, about 3% of the joint loss at small scale, and it vanishes at 9B.” Already measures step 2 globally. KV4/S4 excess is +0.047 nats on 2B and −0.002 on 9B. Global additivity leaves block ranking unresolved.

[GateSight](https://arxiv.org/html/2610.14754v2), Dec 2026, §5.4 Table 3. “GateSight transfers unchanged to online 32K <think> decoding”. Recurrent signals predict future deletion utility. Qwen3.8-27B AIME24/25 scores 86.7% at 2,048 entries/head versus 95% full. Eviction, without state-precision intervention.

[DeltaS](https://arxiv.org/html/2609.27470v1), Sep 2026, §3.3. “Later eviction steps reuse the scores assigned when each chunk was processed.” State drift guides streaming retention, without measuring conditional damage.

[Geodesia-KV](https://arxiv.org/html/2608.23599v1), Aug 2026, §3.2. “Once a block exits the recent window (regulated via a retire_after parameter), its assigned precision becomes immutable.” Implements historical page demotion using attention and distortion.

[PM-KVQ](https://arxiv.org/html/2505.18610v2), Jul 2026, §3.2 Eq. 4. “i represents the i-th transformer block”. Gradient sensitivity allocates precision across layers before inference, unlike historical-page selection.

Candidate IDs — † denotes project listing only.

arXiv:2611.38968 | part | Global factorial precision interaction.
arXiv:2610.14754v2 | part | Recurrent predictors drive online eviction.
arXiv:2610.14754 | part | Same GateSight work, earlier listing.
arXiv:2609.27470 | part | State drift ranks chunks.
OpenReview:b47jrUdTcU | part | † StacKV combines recurrent updates and age. PDF blocked by browser verification.
arXiv:2608.23599 | part | Causal page precision allocation.
arXiv:2605.08317 | part | RDKV §3.2 allocates once after prefill. https://arxiv.org/html/2605.08317v1
arXiv:2505.18610v2 | part | Calibrated layer sensitivity.
arXiv:2505.18610 | part | Earlier PM-KVQ listing.
arXiv:2611.01909 | part | State transplant redirects queries, §5 Fig. 4b. https://arxiv.org/html/2611.01909v1
arXiv:2612.20573 | part | Masks softmax access to isolate recall. https://arxiv.org/html/2612.20573v1
arXiv:2612.08134 | part | † Visual KV versus state ablation.
arXiv:2612.21548 | part | † Training changes which memory carries answers.
arXiv:2609.04434 | part | † Separates recall and behavioral control.
2026.findings-emnlp.2061 | part | † Same cache-swap study.
arXiv:2612.23920 | part | † Tests recurrent-to-KV information transfer.
arXiv:2609.33093 | part | † Cache transplant attribution.
arXiv:2609.32942 | part | † Retrieval handoff interventions.
arXiv:2612.01267 | part | † Memory specialization and state precision.
arXiv:2606.27510 | part | † Multiple-mediator interaction attribution.
OpenReview:Ha1JYBbjAn | part | † Precision interactions across heads.
rStation:kv_cache_pareto_frontier/1 | part | † Hybrid question-guided page upgrades.
arXiv:2609.02029 | part | † Hybrid head residency budgets.
arXiv:2610.18642 | part | † Gradient-weighted allocation.
arXiv:2611.10096 | part | † Coordinated precision across agents.
arXiv:2610.19605 | part | † Pair-norm key precision.
arXiv:2510.01290 | part | † Thought-level precision.
arXiv:2608.28911 | part | † Semantic precision assignment.
arXiv:2512.19206 | part | † Query-aware precision.
arXiv:2605.06675 | part | † Separable rate-distortion allocation.
arXiv:2612.22714 | part | † Query-calibrated distortion.
arXiv:2611.29497 | part | † Constant-budget reasoning utility.
arXiv:2610.05685 | part | † Decode precision versus retained count.
arXiv:2612.18060 | part | † Dynamic physical precision reclamation.
arXiv:2612.14202 | part | † Mixed-precision serving policies.
arXiv:2610.11245 | different | † Read precision with retained refinement bits.
arXiv:2610.36950 | different | † Learned prompt codec.
arXiv:2609.30950 | different | † Recurrent-only sensitivity.
arXiv:2611.07552 | different | † Recurrent-only projection.
arXiv:2612.28739 | different | † Recurrent-only rank allocation.

Need and decision

Hybrid reasoning servers already face a measured 8.3-point eviction gap in GateSight. That is not the proposed method’s recoverable gain. Current evidence favors preserving state precision and compressing KV first.

Compare against GateSight scores adapted to the identical precision ladder, Geodesia-KV, RDKV, PM-KVQ, age, uniform KV4 and unconditional measured block loss. First measure conditional rank reversals and oracle allocation gain on held-out continuations. Count state, residuals, metadata and scoring overhead. Stop if conditioning adds no reproducible gain at matched bytes.
```

# Claude: GO
```
VERDICT: GO
No one has measured what the question asks for. That is the loss on the output when one KV block in a hybrid is lowered while the recurrent state is kept, set against the loss from making the state coarser, used to choose blocks at a fixed memory. Size unknown, so this is the first measurement. Two published results argue against a large effect. (1) The joint study finds that KV and state errors "add almost exactly" and can be "allocated almost independently". (2) At uniform KV4 the KV costs ≤0.03 nats. Any gain is likely only below 4 bits.

Closest works (full text opened unless marked):
- arXiv:2611.38968 (2026-11), Joint KV/state quantization. §2 uses "uniform group quantization within each memory" and leaves intra-memory schemes "to future work". It shares the joint KV/state budget on Qwen3.5. It differs at the block-choice step: it picks one global (b_kv, b_s) pair.
- arXiv:2609.27470 DeltaS (2026-09). §3.2 says a chunk that "changes the state only slightly" is already in memory and can be evicted. Reversing the ranking costs 9.0 LVBench points (§5.2). This is the same intuition as the question, but it uses a state-drift proxy, does eviction rather than precision, works on streaming video, and has no counterfactual price.
- arXiv:2610.14754v2 GateSight (2026-12). §3.2 reports that high-utility KV entries arrive where GDN heads "clear prior state and write salient updates". This uses state signals to predict KV use, which partly points the opposite way to "the state carries it, so the KV is cheap". It does eviction only.
- arXiv:2505.18610v2 PM-KVQ. §3.2 Eq. 5 is s = ‖G_K ⊙ (K − Q_b(K))‖₁ + … (gradient × error). It is tested on Transformers only.
- arXiv:2611.07605 (opened). It defines "redundant if recoverable from the other KV entries", meaning KV-to-KV with no state term.
- Seen only as abstract: RDKV 2605.08317 (per-token "distortion on the attention computation") and Geodesia-KV 2608.23599. StacKV on OpenReview would not open (browser check).

Ids from the files:
2611.38968 part (global widths) | 2609.27470 part (proxy, eviction) | 2610.14754 part (eviction, utility) | b47jrUdTcU StacKV part (unverified, would not open) | 2505.18610 different (gradient×error, dense) | 2605.08317 different | 2608.23599 different | 2610.18642 MultiAlloc different | 2611.10096 different | 2612.22714 DEFECT different | Ha1JYBbjAn different (per-head, dense) | rStation/1, rStation/4 different (query-guided pages) | 2612.23920 part (KV-only keeps 93.7–98.2% of SQuAD answers: the state does not carry exact content) | 2609.04434 / emnlp.2061 part (recurrent-only scores 0% on retrieval but keeps 70–80% on language) | 2612.08134 part (removing visual KV is cheap after ingestion) | 2609.30950 different (state only) | 2612.21548 different (training)

Is the need real: yes. People serving Qwen3.5 or Qwen3.6 hybrids at long context (HeadWiseKV, KVCC, GateSight) still use uniform FP8 or KV4, or evict. Nothing they use today ranks KV blocks by how much of them the state already carries. The memory-role papers above suggest the premise fails for exact retrieval, where the state carries 0%, and may hold for language and style content. So the split should be measured per task type.

Baseline a plan must beat: PM-KVQ gradient×error at block level, run on the same hybrid at the same packed bytes. Also include the GateSight/DeltaS state signal used as a precision score, plus an age or recency rule (KIVI-style), and the global (b_kv, b_s) frontier from 2611.38968.
```

Sources: [2611.38968](https://arxiv.org/html/2611.38968) · [DeltaS](https://arxiv.org/html/2609.27470) · [GateSight](https://arxiv.org/html/2610.14754v2) · [PM-KVQ](https://arxiv.org/html/2505.18610v2) · [Gating Mechanism of KV Eviction](https://arxiv.org/html/2611.07605) · [RDKV](https://arxiv.org/abs/2605.08317) · [Geodesia-KV](https://arxiv.org/abs/2608.23599)


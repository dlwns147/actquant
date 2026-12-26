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

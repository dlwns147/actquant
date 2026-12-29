```
VERDICT: GO. Nobody has published a runtime cascade under one hybrid memory cap: precision cuts first, then recurrent-state key rows dropped by measured effect. The step it would buy (items that end correctly instead of hitting the cap) has not been measured, so size unknown and that is the first measurement. The one measured price of dropping rows is large: 50 % key channels kept on the GDN layers of Qwen3.5-2B takes RULER16K from 85.97 to 67.56 (2612.12939 Table 3).

Closest works (full text opened unless marked):
- arXiv:2612.12939 (2026-12), §3.2 Eq. 6: "Structured pruning removes channels along the shared query–key dimension". The score is the summed squared mask gradient of next-token loss. Shares the row unit and the ranking by measured effect. Differs at the trigger: one offline cut, no KV, no cap, no long generation. PDF would not open; HTML did.
- arXiv:2611.07552 SPARE (2026-11), §3: "projection bases and rank allocations are determined through offline calibration and remain fixed during inference". Table 1: SPARE-H 61.55 vs native-channel DRRQR 45.71 at the same 12.656 MiB. Shares per-head state budget. Differs: projected basis, static, no KV, 48-token answers.
- arXiv:2602.04852 (2026-02), Table 2: at 50 % key channels before recovery fine-tuning, GDN-1.3B Grad scores 17.4 Wikitext vs 26.5 for L1. A gradient ranking is the strong row criterion. Pure GDN, no cap.
- arXiv:2603.08727 ARKV (2026-03), §IV-F: tokens are ranked once into BF16 / FP8 / "Evict remaining tokens". This is a one-shot partition, not demote-then-evict. Dense models only, no state.

Ids from the files:
2612.12939 part (static trigger) | 2611.07552 part (static, basis) | 2602.02195 part (whole heads) | 2612.28739 part (online rank by energy, not effect) | 2611.14246 part (SVD, FP32; notes only) | 2608.30386 part (checkpoints, decay heuristic; notes only) | 2610.36617 part (Mamba-2 basis) | 2612.02307 part (value basis) | 2612.12939-adjacent 2610.39931 GGA part (same gradient-cost idea, widths not rows) | 2611.38968 part (uniform widths) | 2505.18610 PM-KVQ part (the schedule itself, no state) | 2603.08727 part (no cascade, no state) | 2605.08317 part (KV-only joint evict+quant) | 2612.18060 part (runtime KV reclaim, no state) | 2510.10964 part (evict vs quant flips at size) | NeurIPS2026-LCFM-173810 part ("worth no more than dropping the state" at 32K) | 2609.02029, 2610.14754, 2611.40486 different (KV tokens/heads).

Is the need real? Yes. Anyone serving a hybrid at a hard cap with long outputs meets it. Today they either take a fixed lower state width (GGA+PW 2 bit) or pick an offline per-head rank (SPARE-H, Corrected Fisher). After that the run cuts off, and in your metric a cut-off counts as wrong.

Strongest comparison: at the cap where the PM-KVQ schedule stalls, (a) a GGA+PW state width step down and (b) a static Corrected-Fisher or SPARE-H cut set at the same bytes. The cascade must beat both, not only the no-drop arm.

Settings published work sets otherwise or shows to matter:
- Ranking horizon: Fisher from a 2K window undervalues long-memory heads (RULER16K 63.32 vs 67.56 corrected vs 66.98 from a 32K window; 2612.12939). Your "later token" horizon must be stated.
- Row basis: projected beats native channels by 15.8 points (SPARE Table 1). Dropping native rows is the weaker choice. Key-side rotation is an exact GDN invariance (2610.39418, notes only).
- Error feedback (S arm): raises 4-bit state accuracy from .045 to .345 (2611.38968). Leaving it out is the inherited choice.
- Exact first token: PM-KVQ keeps it. Your 128-token window differs (inherited).
- Cap by ledger, not peak: prefill chunking moved peak by 23 % at 128K (2512.01953 / eacl-industry.9). The peak is still owed.
- Sampling: OPEN (inherited, unread).
- Others (W4 AWQ, KIVI Hadamard code, PW queue 8, item selection, metric): no published work sets them otherwise.

Seen only in listings or notes: DASC, FastRebase, SinkState, LinQuant, LCFM-173810.
```

Sources:
- [arXiv:2612.12939](https://arxiv.org/html/2612.12939)
- [arXiv:2611.07552 SPARE](https://arxiv.org/html/2611.07552)
- [arXiv:2602.04852](https://arxiv.org/html/2602.04852v1)
- [arXiv:2603.08727 ARKV](https://arxiv.org/html/2603.08727)
- [arXiv:2602.02195](https://arxiv.org/abs/2602.02195)
- [arXiv:2608.30386 DASC](https://arxiv.org/pdf/2608.30386)
- [arXiv:2612.28739 FastRebase](https://arxiv.org/pdf/2612.28739)
- [arXiv:2611.38968](https://arxiv.org/pdf/2611.38968)

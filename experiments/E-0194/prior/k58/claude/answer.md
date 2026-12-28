```
VERDICT: GO
Still open: which GDN heads can forget (by lower state width or a faster decay κ) at a fixed packed-byte cap, and whether that lifts solving or only finishing once the state is 2–8 bit. Nobody has measured this per head (size unknown, so it is the first measurement). For unquantized models with every head edited, the "solving or finishing" part is answered: finishing.

Closest works:
- arXiv:2611.40077 (2026-11, HTML opened). Every head gets the same edit, A_h += ln κ. §4.3: "most of the 2B model's net gain of 50 questions comes from responses that now finish"; accuracy on finished responses "fell in eight of the nine development settings" (Limitations). Table 1, 2B MATH-Dev: budget hits 32→20 %, finished accuracy 97.8→95.0 %. Limitations list "edits restricted to some layers" as untested. It differs at the per-head step and has no quantization.
- arXiv:2612.29580 (2026-12, HTML opened, first 100K characters). §4.3: decay alone predicts each head's update loss, rank correlation "at least 0.96". Keeping "the slowest 10% in fp32 removes most of the degradation, whereas … a random 10% … removes none" (88 % [77, 99]). Table 10: finished-only accuracy is flat or rises, so the loss is non-finishing. Only bf16/fp16 state, no byte cap.
- arXiv:2608.27513 DAMP (abstract only): decay-based error retention picks key channels for FP16, the rest INT8, offline.
- QBitDelta (Research Square rs-12098009; seen only in a search snippet, the page would not open): per-head bits from error survival, no accuracy needed; "scalar decay alone reproduces >96 % of bit choices"; reported on KL and RACE, no long generation.

Ids:
2611.40077 part (head step) | 2612.29580 part (bit width, cap) | 2608.27513 part (task) | 2610.39931 part (cost is gradient-based, not about forgetting) | 2611.38968 different (uniform widths) | 2609.30950 part (NLL only) | Jeevash23 part (imposed half-life, short text) | NeurIPS2026-LCFM-173810 part (per layer) | 2609.04098 different | 2608.30386 different | 2610.15709 different | 2610.14754 different | 2510.08525 part (KV heads, RL) | 2606.02011v2 part (weights) | 2612.11997 part (weights) | 2609.33477 different | 2612.07603 different | liquid-antidoom different

Need: it is real. Deployers choose per-head state width today by decay or error-survival rules (DAMP, QBitDelta, 2612.29580), or apply κ to all heads. None of these is checked on long-output accuracy at a byte cap.
Baseline to beat: per-head width from decay alone (the slowest heads get more bits), plus κ = 2 on every head, at equal bytes. The plan should also report finished-only accuracy, as in 2611.40077 Table 1.

Settings:
- Sampling: 2611.40077 and the Qwen3.5 card use presence penalty 1.5 (Table 2), which ours does not state. 2612.29580 uses temperature 0.6. Both move length and loops. OPEN, inherited.
- Cap: 2611.40077 uses 34K, and its κ gain lives in cap hits (32→20 %). Our shorter class lengths should show the effect more.
- Items: we drop items the original never ends. That removes exactly the unfinished pool where κ gained (79 of 161). This favours a no-κ result.
- κ = 2 was picked on unquantized bf16 with an fp32 state. Low-bit state already raises hits (+21.4 pp for bf16 alone), so the right κ may differ. Inherited.
- Metric: unfinished counts wrong, as in 2611.40077. Forcing an answer recovers a median 20 % of lost accuracy (2612.11997), so report it beside, as planned.
- Exact window: PM-KVQ's paper also keeps the first token exact.
- Weights W4, KV code, PW codec, clip/λ: no published work sets these otherwise for this question.
Not opened: QBitDelta (snippet only); DAMP full text (abstract only); 2611.40077 Limitations and 2612.29580 App. D seen only in part.
```

Sources: [2611.40077](https://arxiv.org/html/2611.40077) · [2612.29580](https://arxiv.org/html/2612.29580) · [DAMP 2608.27513](https://arxiv.org/abs/2608.27513) · [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1) · [2612.11997](https://arxiv.org/abs/2612.11997)

```
VERDICT: STOP
The core premise has already been measured. In a hybrid, KV error and recurrent-state error interact only weakly, and the interaction is super-additive. That is the opposite sign from the overlap discount the method would price. A researcher who uses two separate sensitivities loses about 3% of the joint loss, and nothing at 9B (arXiv:2611.38968 §7.1).

Closest works
- arXiv:2611.38968 (2026-11, HTML read). Abstract: "The two errors are only weakly super-additive, so the memories can be allocated almost independently." §7.1: "real but small, about 3% of the joint loss at small scale, and it vanishes at 9B" (+0.029/+0.047/−0.002 nats). Shared: one budget split between KV and state, priced jointly. Differs at the "when" step: uniform widths only, measured at 512 tokens (checked at 1,024 on 4B), no per-head or per-block pricing (§2, §7.2).
- arXiv:2612.23920 (2026-12, first 100k of 180k characters read). §4.4: "KV∗-only shifts 93.7-100% of outputs ... S∗-only shifts at most 3%." §5: decodable state "need not govern either the answer". Shared: what each memory still holds of old content. Differs: no compression and no allocation. It shows little usable duplicate content, so there is little overlap to discount.
- arXiv:2610.14754v2 GateSight (2026-12; PDF would not open, first 100k of HTML read). Uses GDN signals to predict KV utility. The state is a fixed cost ("all 48 GDN states occupy a fixed 144 MB"), so it is not co-allocated. Differs at the pricing step: the state is a predictor, not a stand-in.
- arXiv:2608.30386 DASC (2026-08; PDF would not open, first 100k of HTML read). §3.2: removing KV gives zero accuracy, removing state checkpoints "changes it by at most one point", but this "does not establish general state redundancy". The state budget does not depend on what the KV holds.

What is left: per-head or per-block conditional prices as the text grows past T⋆≈768. The size is unknown. Uniform-level results (wrong sign, ~3%) and the swap results (state carries ≤3% of answers) suggest it is small. Neither would turn an independent allocation into a different one.

Need: real. Engines must split memory. Today SGLang uses a fixed --mamba-full-memory-ratio (0.9) and vLLM a unified block size (seen in a search summary only). Research practice is a measured grid with a Pareto frontier (2611.38968 §4.5).
Baseline to beat: independent per-memory sensitivities plus a joint (b_kv, b_s) grid frontier (2611.38968), with GGA+PW for state widths (2610.39931).
Search listing only: IMPQ 2509.15455 and CLADO 2307.05657, pairwise interaction terms for weights only.

IDs
2611.38968 same (pricing step, interaction measured)
2612.23920 part (overlap measured, no allocation)
2610.14754 part (state predicts KV, no co-allocation)
2608.30386 part (state redundant only for recall, separate budgets)
2026.findings-emnlp.2061 part (KV-only/recurrence-only division of labour)
2609.04434 part (same division, no budget)
2612.21548 different (training changes memory roles)
2612.20573 part (softmax free-riding = overlap; no allocation)
2612.01267 different (state codec only)
2609.02029 different (KV residency, state native)
2610.39931 different (state only; baseline)
2609.30950 different (state only)
2612.21564 part (codec coupling via a shared anchor, not KV/state)
2609.24298 different (KV only)
2611.07552 different (state rank only)
2612.28739 different (state rank only)
2609.25053 different (cross-model transfer)
2612.17776 different (prefix caching, no precision)
2612.07603 different (state precision only)
2510.10964 different (dense models, no state)
```

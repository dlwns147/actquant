Only one gap survives stage 2: whether the 8-bit RTN state collapse is rounding bias, decided by testing a zero-byte unbiased rounding rule against error feedback. The second source killed all three stage-1 entries in their original form.

**What happened to the stage-1 entries**
- **Entry 1 (is RTN state damage bias or noise?): already answered in theory, but one part stays open.** Khilar's "Low-Discrepancy Dither" paper (arXiv:2609.39185) already proves RTN erases sub-half-step updates, so its error grows linearly. It also shows SR's error grows as a random walk and that a deterministic Weyl dither stays unbiased with bounded error. "Lost in Rounding" (arXiv:2611.12127) infers RTN bias from an SR contrast at bf16. What none of them tests: the dither paper covers Mamba models (pure and hybrid), not delta-rule GDN, and uses KL rather than task accuracy. It leaves error feedback (EF) out because EF doubles state memory. Meanwhile the joint KV/state paper and the scale-state paper find SR worst on GDN hybrids. That contradiction, decided at equal stored bytes, is the gap below. My dead-zone theory, the per-head SR rule and the claim that energy-based allocators are mis-specified are dropped as already published or untested here.
- **Entry 2 (static allocations trade early for late decode positions): died.**
  - The early-position deficit rests on one unaudited line (E-0049 feasibility, +0.0037). The audited E-0049 line puts the equal-byte early excess in the pivots' byte overhead, a simpler explanation.
  - A precision schedule by content age is essentially GGA's pure-write window (PW, in arXiv:2610.39931), which is already published.
  - The dither paper reports RTN best for the first few hundred to ~2,000 steps on Granite and worse afterwards. That is a rounding-rule horizon effect, a rival explanation that needs no allocation story.
- **Held entry (why early GDN layers dominate): died.** arXiv:2611.01909 (Encode–Address) already shows early GDN layers build the retrieval query; deleting G0 drops 9B retrieval to 0.01. The map's searches show circuit-role allocation in hybrids is already well covered, so it would almost certainly be a duplicate.

```gaps
gaps:
- title: "Is the reasoning collapse of RTN-stored GDN states a rounding bias that zero-byte unbiased rounding removes, or does it need error feedback's stored residual?"
  root_question: "In delta-rule hybrids, does a deterministic unbiased rounding rule at no extra memory recover what error feedback recovers, deciding between the bias account (Lost in Rounding, low-discrepancy dither) and the account in which stochastic/unbiased rounding is the worst choice at low bits (joint KV/state paper, scale-state paper)?"
  contribution: "If the bias account wins: the 8-bit-state GSM8K collapse on Qwen3.5-4B is removed by a rounding rule that adds no bytes, so EF's stored residual (which doubles state memory) and SR's 2-4x kernel cost are unnecessary. State-quantizer recipes (LoReS SR, PACE, the joint paper's EF recipes) and serving engines change their default rounding. If it loses: Lost in Rounding's mechanism does not carry over from bf16 to integer GDN states, and EF's benefit comes from something other than unbiasedness."
  source_type: "lit-lit"
  source: |
    - arXiv:2611.12127 (bf16 RTN state lengthens reasoning; SR restores Qwen3.5-9B to FP32 accuracy; 'RTN bias inferred from the SR contrast, not tested directly'). Without it, nothing shows the bias effect on GDN at task level, and the bias rival is only theory.
    - arXiv:2611.38968 (8-bit RTN state: GSM8K 0.600 -> 0.345; EF restores it; SR is the worst option and matched random noise does far more damage than RTN). Without it, there is no opposing account and no EF arm.
    - arXiv:2609.39185 (Lemma 1: RTN erases updates below half a step, so error grows linearly; Weyl dither is unbiased with error below C*s*(1+log T); Weyl beats SR in 15/15 cells; EF untested because it doubles memory). Without it, there is no zero-byte unbiased arm and no quantitative horizon prediction.
    - arXiv:2610.15139 ('SR is not the remedy'). It sharpens the opposing account; removing it weakens the rival but leaves the test unchanged.
    - arXiv:2609.38166 (LeapQuant: SR lowers bf16 error at 64K by about 3x but makes INT8 diverge). This is the width-dependent flip the test must locate; without it, the 4-bit arm's prediction has no published anchor.
    - Our E-0054 (Qwen3.5-4B: S8 no EF 0.380, S8+EF 0.610, fp 0.585) only replicates the joint paper on our verdict model. It sets the PoC's effect size and power but changes neither question nor rival, so it is calibration, not a source.
  first_pass: "Stage-1 entry 1. The second source showed the bias-vs-noise theory is already published (arXiv:2609.39185) and the bias inference at bf16 is published (arXiv:2611.12127). The surviving part is the untested equal-byte decision on GDN integer states between zero-byte unbiased rounding and EF, where the published accounts conflict. The dead-zone allocation-cost claim was dropped."
  thesis: "T-4 (hybrid W/KV/state quantization): fixes the per-component state quantizer (rounding rule) before any state-bit allocation, as §2a's component survey requires."
  hypothesis: |
    Bias account: the 8-bit RTN collapse comes from erased sub-step updates, whose error grows linearly with steps.
    - Any unbiased rule with bounded accumulated error removes it. At 8 bits, Weyl dither recovers ≥80% of EF's GSM8K gain at 8 b/v versus EF's 8+16. Cap hits and output length return to fp levels.
    - At 4 bits, the bias account predicts a horizon crossover: Weyl's teacher-forced excess NLL is above RTN's before roughly T* ≈ (s/δ)² steps and below it after. Here s is the quantization step and δ the median per-step update magnitude per head, measured on calibration text. So the crossover position should scale with the measured (s/δ)², not sit at a fixed step.
  rival: |
    Joint-paper / scale-state account: at integer widths, RTN's idempotence is benign. Any stochastic or dithered rule adds per-step noise (variance s²/6 against s²/12) that the delta-rule recurrence accumulates. EF works because it carries the exact residual, not because it is unbiased.
    - At 8 bits: Weyl ≤ RTN + 30% of the EF gap.
    - At 4 bits: Weyl is worse than RTN at every position bin (no crossover).
    Simplest rival (resolution): Weyl helps a little at both widths with no position dependence.
  estimand: "Recovery fraction R = (acc_Weyl8 − acc_RTN8) / (acc_EF8 − acc_RTN8) on paired GSM8K items, Qwen3.5-4B, state-only quantization (weights and KV in BF16)."
  poc: |
    Units: 300 fresh GSM8K test items not used in E-0054 (eligible 1,319), thinking mode, a 4,096-token cap identical across arms, answer extracted only from completed generations. Cap hits are reported separately (E-0054 credited capped outputs).
    Arms, all g128 and with bytes counted including scales:
    - RTN-8, Weyl-8 (8 b + scales), SR-8, EF-8 (8 + 16-bit residual)
    - Equal-byte EF-6+2 (6-bit state plus a 2-bit residual relative to the step = 8 b), the honest EF at matched cost
    - PACE-4/8 (6.44 b, the strongest published integer state quantizer, already implemented in E-0054) against Weyl-6.44 (mixed 6/7-bit uniform at the same bytes)
    4-bit crossover arm: teacher-forced excess NLL in position bins (0-256, 256-1024, 1024-4096) on 200 MATH-500 traces for RTN-4, Weyl-4 and EF-4. The per-head (s/δ)² is measured on 32 WikiText segments, not on verdict items.
    Precision: at E-0054's gap (≈0.23 accuracy), the paired SE of the Weyl−RTN difference is ≈0.035 at n=300, so R is estimated to about ±0.15 (SE).
    GPU-hours: about 7 generation arms × ~2.5 A100-h plus NLL passes ~6 h, so ≈25 A100-h, within the 64 cap. One-item smoke first.
  win_kill: |
    - Win (bias account): R ≥ 0.8 with lower 95% bound ≥ 0.5, Weyl-8 cap hits within the fp ±interval, and Weyl-6.44 ≥ PACE-4/8 − 0.03 at equal bytes. Basis: 0.8 mirrors the dither paper's claim that unbiasedness carries the gain; 0.5 rejects 'mostly not bias'. Effect: the T-4 state quantizer becomes Weyl-dithered integer storage with no EF residual, and the state-bit menu is re-derived under it.
    - Kill (noise/idempotence account): R ≤ 0.3 with upper bound < 0.5 and no 4-bit crossover. Effect: EF (at counted bytes) or PACE is the T-4 state quantizer, and Lost in Rounding's mechanism is marked bf16-specific.
    - Partial: 0.3 < R < 0.8, or a crossover whose position does not scale with (s/δ)² (rank correlation < 0.5 across heads grouped by quartile). Then neither account suffices; report it and do not adopt either rule.
    The equal-byte EF-6+2 arm decides whether EF itself survives matched cost. If EF-6+2 < Weyl-8, EF is dominated regardless of mechanism.
```

**What I couldn't verify**
- I didn't read the Lost in Rounding paper itself. Its numbers come from the literature map and an aggregator mirror (opentrain.ai), not from arXiv.
- I read only the first 100,000 characters of the dither paper. Its appendix, including a possible width crossover, is unread.
- I didn't read the PACE paper (arXiv:2610.29545); its 6.44 b figure comes from our E-0054.
- I couldn't confirm whether the joint paper's "40% of bf16 cache" recipe counts the EF residual.
- The map gives layer-0 state sensitivity as 80% on 4B; I saw only the 0.8B figure (38%).
- The (s/δ)² crossover formula is my own scaling from the dither paper's bounds, not a published result.

```searches
searches:
- {query: "\"Lost in Rounding\" bf16 recurrent state hybrid reasoning stochastic rounding think longer", where: "web/arXiv", hits: ["arXiv:2611.12127 Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer", "arXiv:2609.39185 Low-Discrepancy Dither for Quantized Recurrent State Caches"], open: "bias inferred from SR contrast; no integer-width GDN test; EF not compared"}
- {query: "recurrent state quantization rounding bias versus noise swamping small updates error feedback stochastic rounding crossover linear attention", where: "web/arXiv", hits: ["arXiv:2609.38166 LeapQuant (SR helps bf16, INT8 diverges)", "arXiv:2610.15139", "arXiv:2610.15709"], open: "no width/horizon crossover model tested on GDN; no EF vs unbiased rounding at equal bytes"}
refs:
- {id: "arXiv:2609.39185", title: "Low-Discrepancy Dither for Quantized Recurrent State Caches", url: "https://arxiv.org/html/2609.39185", checked: "2026-12-09"}
- {id: "arXiv:2611.12127", title: "Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer", url: "https://arxiv.org/pdf/2611.12127", checked: "2026-12-09"}
papers:
- {id: "arXiv:2609.39185", date: "2026-09", result: "Weyl low-discrepancy dither beats SR in 15/15 cells (KL −11 to −49%, median 31%); INT8 Mamba-2 130M KL ×1e-3: RTN 26.9, SR 4.15, Weyl 2.83; RTN error grows 4-45× over 4,096 steps; Weyl kernel cost 1.00-1.13× RTN, SR 2-4×; RTN best early on Granite", assumption: "idealized random-fraction regime; FP32 elsewhere; Mamba/Mamba-hybrids only", endpoint: "teacher-forced KL over 4,096 steps, 8 documents", open: "no GDN/delta-rule models, no task accuracy, EF untested (doubles memory), why RTN wins early on Granite, no clean width crossover", contradicts: "arXiv:2611.38968, arXiv:2610.15139 (on SR/unbiased rounding)"}
```

Sources:
- [Lost in Rounding (arXiv:2611.12127)](https://arxiv.org/pdf/2611.12127)
- [Lost in Rounding, opentrain.ai mirror](https://www.opentrain.ai/papers/lost-in-rounding-bf16-recurrent-state-makes-hybrid-reasoning-models-think-longer--arxiv-2611.12127/)
- [Low-Discrepancy Dither for Quantized Recurrent State Caches (arXiv:2609.39185)](https://arxiv.org/html/2609.39185)
- [LeapQuant (arXiv:2609.38166)](https://arxiv.org/pdf/2609.38166)
- [vLLM-Ascend LeapQuant RFC](https://github.com/vllm-project/vllm-ascend/issues/21097)
- [When Dynamic Scaling Fails (arXiv:2610.15139)](https://arxiv.org/html/2610.15139v2)
- [Preserving Updates (arXiv:2610.15709)](https://arxiv.org/pdf/2610.15709)

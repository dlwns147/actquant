# Codex: GO
```text
VERDICT: GO — Whether protecting answer syntax and solution inclusion separately permits more aggressive forgetting at equal recurrent-state memory remains unmeasured; size unknown.

The proposed steps
1. During calibration, perturb individual heads and layers during answer generation. Separate malformed strings from omitted solutions.
2. Measure effective forgetting under each candidate state precision.
3. Choose one fixed allocation satisfying both answer requirements while permitting beneficial forgetting elsewhere.
4. Test whether unrestricted generation finishes sooner without sacrificing correct answers.

Closest published work

[Cannot Forget, Cannot Stop](https://arxiv.org/pdf/2612.29580), December 2026. Table 1, Qwen3.5-9B, excess budget hits and accuracy versus FP32:
“No head (bf16) 0 +21.4 −19.8 0”
“Slowest 10% 77 +2.6 −3.0 88 [77, 99]”
Already identifies vulnerable heads and protects them selectively. Appendix E directly manipulates effective memory. Selection follows decay, without separate answer-writing constraints.

[Forget Faster, Think Shorter](https://arxiv.org/pdf/2611.40077), November 2026. §1, p.3: “On held-out MATH-500 it shortened thinking by 11.7–18.6%, with no detected drop in accuracy”. Establishes beneficial forgetting through a global checkpoint edit. Does not allocate memory.

[GGA+PW](https://arxiv.org/pdf/2610.39931), October 2026. §4.2.3: “After fixing this set, let Bint be the budget for” the remaining heads. Already optimizes a fixed global precision assignment using propagated gradients. Appendix C.1 tests individual heads through fixed-sequence replay. Table 1 reports 69.83% versus STEP+PW’s 63.67% on 4B. Neither objective distinguishes the two answer failures.

[RTAQ](https://arxiv.org/pdf/2611.37751), November 2026. Eq. 8: “an expert is termination-aware if it is activated on at least a fraction τ of the closing positions.” Table 5 improves termination from 85.2% to 90.1% at equal weight budget. Protects MoE experts before closing, without testing subsequent answer writing.

[DAMP](https://arxiv.org/pdf/2608.27513), August 2026. §5.1: “The selected indices are determined independently for each layer and head and remain fixed throughout inference.” Uses decay-weighted error retention to protect key channels. It minimizes estimated damage without rewarding useful forgetting.

Need and decisive comparison

Hybrid reasoning serving has a demonstrated problem. Stochastic rounding already largely resolves the 16-bit failure. At lower precision, GGA+PW’s 4B macro-average trails FP32 by 5.71 points at 5.784 effective bits/value (Tables 1, 3). The portion recoverable through these constraints is unknown.

Compare against GGA+PW at matched packed bytes, plus decay-ranked protection and global decay acceleration. First measure malformed, omitted, capped and correct answers separately under identical sampling. Verify that lower precision actually accelerates forgetting, since nearest rounding can reverse its sign.

File screening — full text opened

arXiv:2612.29580 | part | Effective forgetting, selective head protection and stopping.
arXiv:2611.40077 | part | Beneficial forgetting through global decay.
arXiv:2610.39931 | part | Fixed candidate-width allocation and individual-head replay.
arXiv:2611.37751 | part | Termination-specific component protection.
arXiv:2608.27513 | part | Fixed decay-aware channel precision.
arXiv:2609.04434 | part | Separates recall from language control through memory ablation, without precision assignment.

File screening — listing only; no attempted PDF remained inaccessible

2026.findings-emnlp.2061 | part | Same recall/control study.
arXiv:2611.12127 | part | Rounding-induced reasoning inflation and recovery.
arXiv:2609.38169 | part | Error lifetime and precision allocation.
arXiv:2609.30950 | part | Propagated readout distortion.
arXiv:2611.38968 | part | State precision, repetition and error feedback.
arXiv:2611.01864 | part | Accumulation of rounding errors.
arXiv:2610.15709 | part | Preserves lost recurrent updates.
arXiv:2610.15139 | part | State-dependent quantization feedback.
NeurIPS2026-LCFM-173810 | part | Same scale-state feedback mechanism.
NeurIPS2026:173810 | part | Same feedback study.
arXiv:2610.29545 | part | Changes state rounding frequency.
arXiv:2609.39185 | part | Controls accumulated rounding errors.
arXiv:2610.39418 | part | Improves recurrent precision through rotation.
arXiv:2612.01267 | part | Recurrent functional roles and fixed-input precision tests.
arXiv:2612.12939 | part | Memory-length-aware state pruning.
arXiv:2610.36617 | part | Allocates recurrent-state rank.
arXiv:2608.30386 | part | Decay-guided checkpoint compression.
arXiv:2611.07552 | part | Head-specific state projection.
arXiv:2612.02307 | part | Shared basis and adaptive state residual.
arXiv:2611.36893 | different | Compresses checkpoint changes.
arXiv:2609.33051 | different | Preserves full-state writes.
arXiv:2612.23920 | part | Tests transfer of complete answers through memory.
arXiv:2611.01909 | part | Localizes recurrent query construction.
arXiv:2612.21548 | part | Tests recurrent answer transfer after training.
arXiv:2609.32942 | part | Localizes hybrid retrieval.
arXiv:2609.33093 | part | Measures recurrent contributions to recall.
arXiv:2612.20573 | part | Isolates recurrent recall.
github:Jeevash23/inside-deltanet-hybrids | part | Layer wiping and imposed memory half-lives.
arXiv:2606.07560 | part | Identifies helpful and harmful heads by intervention.
arXiv:2510.08525 | part | Learns head budgets from reasoning rollouts.
arXiv:2609.02029 | part | Allocates cache residency by head.
OpenReview:Ha1JYBbjAn | part | Per-head KV precision interactions.
arXiv:2606.02011v2 | part | Parseable answers and loop recovery.
arXiv:2606.02011 | part | Earlier version of loop recovery.
arXiv:2612.11997 | part | Separates compression-induced reasoning failures.
arXiv:2610.19934 | part | Recovers stopping after pruning.
arXiv:2609.03633 | part | Separates closing reasoning from starting an answer.
arXiv:2606.00206 | part | Detects solutions lost during prolonged reasoning.
arXiv:2606.25519 | part | Measures quantization-induced token inflation.
arXiv:2612.12635 | part | Forces termination at a preset budget.
arXiv:2612.12491 | part | Schedules probes to shorten reasoning.
arXiv:2609.04490 | part | Measures precision-dependent recurrent write loss.
sglang#51531 | part | Serving evidence of precision-dependent cutoffs.
arXiv:2609.04098 | different | Quantizes weights and activations.
arXiv:2602.01203 | different | Tests attention-sink dependence.
arXiv:2609.25053 | different | Transfers memory across models.
```

# Claude: GO
The best existing method still loses a measured amount, so the verdict is GO. But nothing I found says how much of that loss is malformed answers or omitted answers, so that split is the first thing to measure.

```
VERDICT: GO — Even the strongest published static per-head state allocation (GGA@44+PW-S8) still loses 12.7 AIME points on Qwen3.5-4B (74.00 vs FP32 86.67) and 2.7 on 9B (84.00 vs 86.67), arXiv 2610.39931 Table 1. Nobody has measured how much of that loss is malformed answers, omitted answers or failure to stop (size unknown), so that split is the first measurement.

Closest works:
- GGA+PW, arxiv.org/abs/2610.39931 (2026-10). §4.2/B.2: errors are measured at candidate widths {2,4,6,8} and weighted by loss gradients; 32 FP16 pivot heads are kept; "Both stages are solved by global dynamic programming"; at deployment it "directly uses the frozen pivot set and bit-width table". It counts cap and repetition stops (cap stops 36.66%→4.61% on 4B). Shares steps 2–3: measured cost at each width, one fixed table. Differs at step 1: heads are found by gradients on WikiText-2, not by answer-writing tests. "Responses without a final answer remain in the evaluation denominator" is all it says: omission is not reported as its own class, malformed answers not at all.
- STEPQuant, arxiv.org/abs/2609.38169 (2026-09). Eq. 8 "min Σ_u L_u d_u(b_u)" (distortion at each width × lifetime weight); "retain the highest-risk units in FP16 as sparse pivots". Format is never measured; it only notes INT4 "can fail to produce valid answers".
- Cannot Forget, Cannot Stop, arxiv.org/abs/2612.29580 (2026-12). Table 1: keeping the slowest 10% of heads in fp32 "removes most of the degradation", 88% [77,99]; a random 10% removes −2%. Its Table 10 classes are "Finished wrong / Cut while thinking", with no format class. bf16 only.
- Forget Faster, Think Shorter, arxiv.org/abs/2611.40077 (2026-11). Scales decay "for every recurrent head in every recurrent layer"; κ=2 raises 2B MATH-Dev from 66.5 to 76.0, mostly through more traces finishing; accuracy among finished responses fell in 8/9 settings. This is the "forgetting helps it stop" step, done uniformly and with no protected heads.
- Quantizing Recurrent LMs Is Easier, arxiv.org/abs/2611.01864 (2026-11). §4.2: "promote the slowest-decaying half" of heads; ranked by decay, not by any task.

Ids from the files:
2610.39931 part (step 1) | 2609.38169 part (step 1) | 2612.29580 part (bf16; heads chosen by stalled updates) | 2611.40077 part (uniform, no quantization) | 2611.12127 part (bf16, no head roles) | 2608.27513 DAMP part (decay picks channels; listing only) | 2611.38968 part (uniform widths) | 2610.15139 / NeurIPS 173810 part (allocation by layer) | 2208.11580 OBC part (DP over measured losses, weights) | 2611.37751 RTAQ part (protects components near </think>, MoE weights) | 2606.02011 part (commitment failure, weights) | 2602.02195 part (head roles by rank, removal not precision) | 2609.30950 part | rStation/6 part (answer-opening format, KV) | 2612.07603, 2610.15709, 2612.11997, 2610.19934, 2606.00206 different (no per-head state allocation) | all other near.md ids different (KV or weight compression, or retrieval mechanics).

Is the need real? Yes. Hybrid serving stores state in bf16 or low bit (vLLM default bf16), and GGA/STEPQuant report large losses at 4 bits. Today people use STEPQuant, or GGA+PW with gradient-chosen pivots, or keep the state at bf16/fp32. Risk: GGA's pivots may already cover the heads your tests would find, and a faster-forgetting arm lowers accuracy on finished answers (2611.40077).

Strongest baseline: GGA@44+PW-S8 at matched packed bytes. Also report STEPQuant@4/6 and slowest-decay-half promotion.

Seen only in listings: DAMP, Lost in Rounding. The arXiv PDFs would not parse for 2611.40077, 2611.01864 or 2610.39931, so I used their HTML versions. Each HTML page was read only to ~100k characters (later appendices not read). The 2612.29580 abstract page gave the abstract only; its HTML opened.
```

Sources: [2610.39931](https://arxiv.org/html/2610.39931) · [2609.38169](https://arxiv.org/html/2609.38169) · [2612.29580](https://arxiv.org/html/2612.29580) · [2611.40077](https://arxiv.org/html/2611.40077) · [2611.01864](https://arxiv.org/html/2611.01864) · [2612.01267](https://arxiv.org/html/2612.01267) · [DAMP 2608.27513](https://arxiv.org/pdf/2608.27513) · [Lost in Rounding](https://www.opentrain.ai/papers/lost-in-rounding-bf16-recurrent-state-makes-hybrid-reasoning-models-think-longer--arxiv-2611.12127/)


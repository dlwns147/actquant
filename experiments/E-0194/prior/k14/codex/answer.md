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
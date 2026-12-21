## Evidence

The common decision is **how many bits to give each head’s repeatedly rewritten historical matrix**. HX1017 changes that allocation, quad changes rounding, and PW protects recent writes while still requantizing history every step. Hold the widths and rounding law fixed. Change which historical state persists between reads. (`tried.md:34–36,42`; `E-0185/results/prereg.md:6,13`)

- Pan et al., [LeapQuant, Tables 2–3](https://arxiv.org/pdf/2609.38166#page=9), already establish periodic commit. On Qwen3.5-9B, INT8 per-window quantization raises AIME 2026 accuracy from 7.1% to 82.4% and LiveCodeBench v6 from 9.2% to 60.6%. Their window-length ablation includes four compensator tokens. Neither comparison prices the buffer against mixed low-bit widths under our cap.
- [GGA+PW, §4.3, Table 1 and Appendix B.4](https://arxiv.org/pdf/2610.39931#page=9) reports Qwen3.5-4B seven-task averages of 50.92% for GGA@4 and 69.83% with PW-S8, using BF16 weights. PW stores eight FP8 vector pairs, repeatedly transforming and rounding their key-side factors. History still undergoes stepwise quantization.
- Our W4/K3/PW-S8 HX1017+quad occupies 6,997,856 bytes. On 40 capped MATH histories, removing a read-visible 3.2% of residual energy throughout 256 writes accounts for 87% of the measured divergence effect. First-write-only removal gives −0.0006 [−0.0023,+0.0007]. At matched energy, random correction is harmful. Two-bit heads exhibit median codec amplification 6.6 at perturbation 0.01, versus 1.0–1.5 at higher widths. (`E-0185/results/finding_exp1.md:3,7–10,20,31,88–91,115–118`; `E-0185/results.jsonl:46`)

## Gap

**Can delaying the historical checkpoint while preserving a rolling interval of uncommitted writes beat both immediate writeback and disjoint-window replay at equal bytes?**

LeapQuant establishes the value of skipping commits. PW establishes the value of keeping recent writes separate. Their evidence leaves open whether the newest writes should enter the checkpoint at every block boundary. That distinction matters when even a small newly introduced residual can be amplified by the next encoding.

Measured recoverable headroom against FP32 state on 350 development items is **+8.3 accuracy points [4.0,12.6]**, comprising MATH +4.5 [−1.5,10.5] and ZebraLogic +13.3 [8.0,18.7]. The absolute ceiling from recovering all 44 FP32-only wins while retaining all HX-only wins is 12.6 pooled points. The paired development comparison has roughly ±4.3 points uncertainty. Deferred-commit gain and its own paired noise remain unknown. (`E-0185/results.jsonl:44`; `question.md:6–7`)

## Hypothesis

Repeated encoding introduces damaging innovations before recent writes have undergone subsequent delta-rule corrections. Keeping those writes outside the checkpoint through a boundary lets their corrections occur before rounding. The strongest rival is that only the number of encodings matters, in which case disjoint windows should perform equally well or better because they permit longer periods.

Test overlapping and disjoint replay at identical period, widths, buffer reservation and dither sequence. Independently compare the longest feasible disjoint period. Reject the overlap explanation if retaining the tail produces no improvement over same-period disjoint replay on fresh paired generation. Fixed-text error alone cannot decide this because every tested write-time price misranked the measured plan exchanges. (`E-0185/results.jsonl:41`; `tried.md:36,43`)

## Idea — retain two writes across each checkpoint

Use all 768 heads. Replace PW-S8 with three persistent BF16 tuples \((k,v,a,b)\) per head. Each costs \(2(128+128+2)=516\) bytes. Three require 1,548 bytes versus PW’s 2,048 FP8 payload bytes before scales. Reserve the existing queue allocation throughout the comparison. Verify actual layout and peak allocation. ([GGA+PW, §5 and Appendix B.4](https://arxiv.org/pdf/2610.39931#page=17); `E-0185/results/finding_exp1.md:10`)

For state orientation \(K\times V\), replay

\[
F_i(S)=a_iS+b_i k_i(v_i-a_iS^\top k_i)^\top .
\]

Maintain checkpoint \(C\) and chronological pending tuples. Append the current tuple in registers. Decode \(C\) and replay all pending transitions in FP32 for the current read. Whenever four tuples are present, encode the intermediate matrix after the oldest two transitions using HX1017 widths and quad indexed by commit count. Retain the newest two tuples unchanged. Compute the current read before introducing that checkpoint’s rounding error. Initialize with an empty queue at the common decode boundary.

**Concrete decision.** In E-0185’s 256-write MATH window beginning at 1024, immediate writeback makes 256 historical encodings. Starting empty, this design makes 127. At write four it commits through write two, preserving writes three and four. Ordinary period-two LeapQuant commits through four. This directly changes when the measured repeated perturbation enters recurrence. (`E-0185/results/finding_exp1.md:7,20,31`)

The width-cost model to test is the realized per-head read error under this checkpoint recurrence at each candidate width, against immediate-writeback error at the same width. Replay preserves cross-write terms. Require correct prospective exchange ordering before using it for allocation. (`tried.md:24,27`; `CHARTER.md:14–23`)

**Cost and controls.** Steady state averages 3.5 transitions and 0.5 encodings per token per head. Fuse replay by value tiles without global temporary matrices. Compare HX1017+quad, period-two disjoint, period-four disjoint, and immediate encoding spending reclaimed queue bytes on width. Measure packed peak bytes and tok/s alongside every arm. The throughput target is 6,000 tok/s, feasibility unknown. (`CHARTER.md:22–27,95–98`)

This revisits the unrun eight-write fold (`tried.md:51`) with a rolling checkpoint that survives boundaries. It also differs from the failed rank-restricted ring by preserving full-dimensional history (`tried.md:13,39`).

**Prediction and retirement.** Incumbent development accuracy is 80.5% MATH and 78.7% ZebraLogic. Candidate accuracy is unknown. Lock all arms before fresh paired 16,384-token generation and score correctness, caps and finished errors separately. Retire if the candidate cannot beat the strongest equal-byte control or fails hardware qualification. (`E-0185/results.jsonl:44`; `CHARTER.md:87–98,116–122`)
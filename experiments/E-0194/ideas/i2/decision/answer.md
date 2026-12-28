## Evidence

X’s strongest unresolved comparison is at 60% memory, 16K tokens. It scores 68.5% against PM-KVQ’s 64.8%, a paired difference of +3.8 points [−1.4, 8.9]. Neither exhausts memory. At 50%, 8K, X beats lowering state all at once by 4.0 points [−0.8, 8.8]. Neither comparison establishes the contribution of the mixed-precision decision itself (`question.md:349,355`).

The most informative failure is the correction experiment. At 3 bits, reducing the measured write bias from .27 to .03 **increased** read error from .076 to .089. The existing correction table also increased it to .083. Inside X, correction gained 3.0 [−2.8, 8.8] and 2.0 [−3.5, 7.5] accuracy points at 4K and 8K (`question.md:356–358`). Earlier static compensation rescued W5S by 10 points but failed on DB7 (`tried.md:105`).

Three published results delimit the opportunity.

- [Huang et al., GGA+PW, abstract](https://arxiv.org/abs/2610.39931) allocate head widths using gradient-weighted residuals and preserve recent writes in FP8. Their seven-task averages with PW-S8 reach 69.83% and 78.63% on Qwen3.5-4B and 9B.
- [Li et al., Preserving Updates, abstract](https://arxiv.org/abs/2610.15709) identify coherent rounding errors and reversed updates. Their directional correction can improve performance despite larger instantaneous errors across four recurrent architectures.
- [Liu et al., PM-KVQ, abstract](https://arxiv.org/abs/2505.18610) progressively narrow KV blocks, reporting up to 8% improvement at matched memory on 7B–70B reasoning models.

These results support studying accumulated error. They leave open whether **the precision from which a recurrent head arrives changes the correction it needs at its new width**.

## Question and gap

Replace the original forgetting question (`question.md:3`) with this one.

**Does progressive narrowing change the optimal write correction even after controlling for head, destination width, calibration inputs and duration at that width?**

If yes, calibrate the correction on the trajectory induced by joint allocation. If no, retain a single table per head and width and abandon dynamic correction as a distinct contribution. This directly addresses the requested formula without introducing additional forgetting (`user_words.md:416–418`).

The distinction matters because the growing KV cache determines when each head changes precision. A fixed-width recurrent state never encounters this transition. KV alone lacks the repeated erase operation computed from the previously quantized state (`facts.md:3–5`).

There is substantial contrary evidence. Earlier state-first and KV-first schedules showed essentially identical damage after their widths met, with ratios .97, 1.03 and 1.01 (`question.md:182`). Accounting for time since narrowing saves only .2–1.2% in forecast damage (`facts.md:10`). A transition-specific effect must survive both objections.

**Recoverable accuracy is unknown.** The absolute ceiling at 60%, 16K is 31.5 points, including failures unrelated to quantization. The existing paired interval spans approximately five points on either side of its estimate. No measured fraction of that ceiling belongs to correction history (`question.md:355`). Use five accuracy points as the proposed minimum consequential gain given this resolution.

## Hypothesis

A head’s existing correction minimizes average write bias. Its relevant target is the error subsequently read from the recurrent state. Those objectives can order corrections oppositely, as the 3-bit example demonstrates.

Let \(M_t^*\) denote the exact replay state, \(e_t=M_t-M_t^*\), and \(F_t\) the unquantized recurrent transition with fixed calibration inputs. For correction parameters \(\theta=(b,c)\), define

\[
r_t(\theta)=Q_{w_t}\!\left(F_t(M_{t-1})+
bD_t+cE_t\right)-F_t(M_{t-1}).
\]

With \(A_t\) the linear part of the gated delta transition,

\[
e_t=A_te_{t-1}+r_t(\theta),\qquad
\delta y_t=q_t^\top e_t .
\]

At a cut, the incoming error and the new rounding residual can reinforce or cancel in the read. The cross product

\[
2\langle q_t^\top A_te_{t-1},q_t^\top r_t(\theta)\rangle
\]

can therefore reverse the preference between two corrections having the same instantaneous bias. This is a within-head recurrence effect. Its empirical motivation is the measured 1.7-fold accumulation relative to independent writes (`facts.md:15`).

The strongest rival is that the erase feedback rapidly removes incoming error, leaving destination-width rounding noise dominant. Then recalibrating on the actual trajectory buys nothing beyond ordinary closed-loop calibration.

## Cheapest decisive measurement

Use the existing step-200 replay, unchanged FP8 PW queue, and X’s actual 50%, 8K schedule. Use 16 complete non-benchmark calibration texts, split eight/eight, reversing fit and evaluation halves. Keep every gate, query, key, value and cut time paired.

For every observed head transition, construct two incoming states by replaying the identical prefix.

1. Follow X’s actual earlier widths.
2. Use the destination width throughout the prefix.

From the cut onward use identical destination widths and identical durations through the next cut or text end. Preserve each branch’s own stored state and PW queue.

Fit the existing two correction coefficients independently under each history using the same least-squares procedure as X. Cross-apply both fitted tables to both histories on withheld texts. Include X’s original table and nearest rounding. Measure normalized squared read error over the complete post-cut intervals, pooling squared numerators and exact-read energies before division. Bootstrap paired whole texts.

The key prediction is **reciprocal preference**. Each history should favor its own fitted table. A table winning on both histories supports ordinary recalibration instead. Report the matched-history improvement over the better history-independent table, with nearest rounding included among controls.

Budget one L40S replay job capped at 2.9 GPU-hours, including the one-text smoke test (`CHARTER.md:122,139–140`). Runtime per replay is unverified. Calibration changes no serving operations or storage.

Retire the history hypothesis if the upper 95% bound on matched-history improvement is below 5% relative read error, or if the preference reverses in neither evaluation half. The 5% screen is a proposed research decision threshold, with no established conversion to accuracy.

**No defensible dynamic-correction method yet.** The existing evidence establishes that correcting mean writes can worsen reads. It does not establish that incoming precision changes which correction wins. That missing comparison determines whether a genuinely dynamic formula is warranted.
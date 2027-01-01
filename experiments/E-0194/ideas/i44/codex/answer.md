## Judgment

**A.** The strongest proposal separates accumulated rounding bias from fresh noise and asks whether the preferred rounding rule changes at a width cut. But replacing the accumulated state with an exact state can produce a reversal that no feasible schedule encounters. Its suggestion to retain the one-bit V diagnostic also violates “ㄴㄴ v 내리는 거 하지마셈”.

**B.** The useful idea is to separate losses caused by the memory limit from losses incurred before it. The proposed KOR calculation already exists, giving +1.68 [−1.44, 4.81] points, and the pooled result is +1.06 [−1.44, 3.59]. Even a precisely measured zero would not establish a ceiling because a compressed trajectory can outperform the original.

**C.** The fixed minimum widths explain why changing the order cannot extend the maximum generation length. They do not establish that different paths to those widths produce equivalent answers, or that independent rounding noise sets an irreducible error floor. Step 421 violates the latest instruction and would answer a different question.

## What survives

**Contribution 1 fails because we optimized prediction fidelity and assumed it ranked solutions.** At .50, all 64 KV units and 617–674 of 768 state heads reach two bits. This limits the choices late in generation. Yet GGA’s state order incurred 1.70 times our prediction divergence and gained 3.75 [0.9, 6.6] accuracy points at 8–16K (steps 383, 387). On Falcon, our order also lost 0.92 points on counter content. The assumption that better fidelity means better answers has already failed. The assumption that order hardly matters remains open.

**Contribution 2 fails because we treated rounding errors as interchangeable across writes.** With \(e_t=A_te_{t-1}+r_t\), the transported old error can reinforce or cancel the new residual. Randomizing residual signs left only .025 of Falcon’s excess divergence at eight bits. On Qwen, stochastic rounding at four bits raised divergence 23.9-fold. Even reducing accumulated read error from .034 to .027 increased divergence (410e). [LoReS](https://arxiv.org/pdf/2611.01864) already addresses correlated rounding through stochastic rounding. The open question is whether the *actual history of falling widths* changes the best decision within a head.

## One test first

Pursue A’s mechanism with **two attainable histories**. Replay eight calibration texts each on Qwen3.5-4B and Falcon-H1R-7B using recorded .50 schedules. For the same head entering the same width, compare early and late preceding cuts. Hold model inputs, current cut time, subsequent widths, write cadence and eight buffered writes fixed. Fork each incoming state into nearest and stochastic rounding. Budget at most three GPU-hours for this diagnostic.

For each history \(H\), estimate

\[
D_h(H)=\sum_{t=\mathrm{cut}}^{\mathrm{next\ cut}-1}
\bigl(\|\delta y_{h,t}^{SR}\|^2-\|\delta y_{h,t}^{nearest}\|^2\bigr),
\]

where \(\delta y\) is the head’s read error against exact replay. A history-dependent codec chooses stochastic rounding when \(D_h(H)<0\), compiling decisions offline from calibration. The rival predicts a stable preference by head and width.

Require a reproducible sign reversal on held-out texts and lower aggregate read error than the best history-blind head-by-width policy, with paired 95% intervals excluding zero. Otherwise park it. Falcon’s existing head selector scored 1.054 times uniform stochastic divergence, so another static selector has little support.

**The accuracy upside is unknown.** W4 alone leads by 1.78 [−1.17, 4.72] points inside the .50 wall. Three points remain plausible but unproved. A passing diagnostic earns a locked comparison on MATH, ZebraLogic and KOR, with counters separately, equal peak memory and packed throughput measured. Reject adoption below three points.

The wrong earlier decision was treating the menu floor as the obstacle and starting step 421 before joint review. Keep the menu fixed.
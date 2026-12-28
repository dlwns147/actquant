**Round 6 answer (Fable)** — I read only PROMPT.md and facts.md here, so nothing from ../c165 is used.

## 1. Possible? Not as a derivation, only through a surrogate

Let p be the 8-bit model's law over continuations y, q_c the law after cut c, and r(y) the hidden right/wrong.

ΔA_c = Σ_y (q_c − p)(y)·r(y) ≈ Cov_p(r, δ_c), with δ_c = ∂log q/∂c and E_p[δ_c] = 0.

- **No sign from the model alone:** any score G(p, q_c) is unchanged under r → 1−r, which flips ΔA_c.
- **Closeness cannot rank above p:** every divergence D(q_c‖p) is minimal at q_c = p, yet the exact 16-bit state is 29 points below a 7 MB plan.
- **The sign is not in the head:** D to 2 bit is +47 maths and −32 puzzles, so it lives in r∘text.

A sign therefore needs a text functional s(y) in place of r: ΔS_c = E_q[s] − E_p[s]. That is label-free but has the form of a reward. If "no reward" covers every s, the answer is plainly: impossible.

"Safe at once" is not certified either:

- Cauchy–Schwarz gives |ΔA| ≤ ½·√(2·X_c·T), which is vacuous for W at T = 8,192 (X = .012).
- X separates W at 2 bit (.012) from V at 3 bit (.0146) by only 20 %, while their puzzle effects differ by 45 points.

## 2. The one surrogate worth a check (needs the user's ruling)

- **Formula:** s = seed agreement, meaning both continuations of one prefix end and give the same final answer string. Value_c = P_{q_c}(agree) − P_p(agree).
- **Measured on:** unlabelled calibration prefixes, with no grading.
- **Why it is not only "ends":** V's puzzles end but are 39 % right, so they should disagree.
- **Check on file:** compute Δagree for every row of the calibration table from the two continuations already stored (assuming they are kept per item and per cut); no GPU needed.
- **Kill rule:** any wrong sign in the seven cells whose accuracy interval excludes 0, or W puzzles below −10.
  - Maths, positive: D2, D3, W.
  - Puzzles, negative: C2, C3, D2, V.
- **Forecast:** 6 of 7 signs right, about 55 % chance of passing. The likely failures are D3 maths (small effect) and systematically wrong puzzle answers that agree.

Caveats:

- On maths it will be driven mostly by ending, so it may break the "not only does-not-end" rule in spirit.
- It is a group-level measurement. Per head it needs Cov(s, δ_h), the same form as the rejected policy gradient, and it is noisy.
- Self-consistency is published, so with X it risks "two methods put together".

Run the check, but plan for 3.

## 3. Contribution left

X is an unsigned per-head price with memory-full as the only trigger. Alongside it, report as observation, not prediction, that a plan beats the exact state by 29 points and that half life does not explain the W/V split.

It must show:

- **.50, 4K and 8K:** a paired interval above 0 against the best of mean 4/5/6 picked afterwards (now +16.4 and +12.7).
- **.60:** now a tie at 4K (75.2 = 75.2) and +4.5 open at 8K. Either a strict paired win at both lengths, or the claim stops at .50 and says "tie at .60".
- **Ablations:** X's final widths fixed from token 0 (is timing worth anything?), and the same trigger with half-life order (is the price worth anything?).
- **W at once (running):** a win is an empirical timing result only. X's price cannot justify it, because before memory is full an earlier cut only adds price. W itself is threshold-free ("slow heads X ends at 2 bit").
- **Maths and puzzles apart:** X's 8K maths is 39.6.

## 4. Papers

- [PM-KVQ](https://arxiv.org/abs/2505.18610) — the baseline: progressive, block-wise KV widths.
- [LASER](https://arxiv.org/abs/2312.13558) — lossy reduction that beats the original; as I recall, chosen with labelled validation data (not re-checked). Nearest to our finding.
- [Semantic entropy](https://pmc.ncbi.nlm.nih.gov/articles/PMC11186750) — label-free agreement across samples as a proxy for correctness.

## 1. Evidence

Haller et al. rank heads by single-rounding error energy discounted by retention, promoting a quarter per layer to eight bits. On Qwen3.5-9B their PACE-4/8 scores 83.7 at 6.82 resident bits versus DAMP INT8’s 83.7 at 9.90 bits. [PACE, §5.3 and Table 1](https://arxiv.org/pdf/2610.29545#page=7). Yao et al. likewise use lifetime-weighted reconstruction distortion for width allocation and account for readout sensitivity when fitting scales. [STEPQuant, §3 and Fig. 2](https://arxiv.org/pdf/2609.38169#page=4).

Li et al. establish a limitation of independently pricing writes. Under four-bit quantization, accumulated squared state error exceeds the sum of individually propagated squared errors by up to 86× at 4K tokens across four recurrent architectures. Mamba2 settles near 4×. They attribute coherence principally to swallowed small updates. [Preserving Updates in Low-Bit Recurrent State Quantization, §§2.2–2.3, Figs. 1–2](https://arxiv.org/pdf/2610.15709#page=4).

Our oracle future-read removal X rescues 88.3% of forced-window damage on Qwen3.5-4B and 85.8% on Nemotron-3-Nano-4B under calibrated RTN. Both beat equal-energy random removal (`question.md:22–24`). The striking exception concerns causal removal V.

| Qwen3.5-9B | Per-write read-error reduction | V/F KL rescue |
|---|---:|---:|
| RTN 8-bit, histories 0–3 | 31.7% | +84% |
| Deployed-style 3-bit, histories 0–3 | 29.5% | −106% |
| Deployed-style 3-bit, histories 5–8 | 33.0% | −240% |

Sources: `question.md:35,40,43`, `facts.md:8–13`. The first deployed pilot failed energy matching. The fresh pilot passed. Three-bit encoding has no active dither (`experiments/E-0186/code/codec186.py:80–88`).

Crucially, the harness squares each write’s propagated read error separately, using recorded R0 future reads, while actual interventions accumulate signed corrections across writes (`experiments/E-0186/code/h186.py:189–202,278–286,294–298`). The reported reductions therefore leave temporal cancellation unmeasured.

## 2. Gap

**Does projecting away individually readable errors destroy cancellation between successive writes under the deployed codec, reversing the apparent benefit of protecting a head?**

This determines whether a per-head width model can rely on retained single-write energy or must preserve signed error trajectories. Li et al. establish coherence in accumulated state space. They leave its change under directional removal in readout space unresolved. Our intervention establishes that future-read directions matter across architectures, but gives no explanation for V’s reversal.

The measured exact-state versus deployed accuracy difference is **8.6 percentage points** over 634 free generations (`facts.md:15`). That is the observed reference deficit, not a proven upper bound on allocation gains. Recoverable gain at equal bytes and paired accuracy noise are unknown. The cheapest existing diagnostic resolves the reversal clearly, with V/F intervals of [0.75, 0.92] and [−4.28, −1.79] on the respective pilots (`question.md:40,43`). Neither interval estimates accuracy gain.

## 3. Hypothesis and discriminating measurement

**Hypothesis.** The deployed codec produces successive residuals whose readable components partially cancel. V disproportionately removes the components providing cancellation. RTN retains a beneficial net reduction. The strongest rival is that accumulated read error decreases under both codecs, but V redistributes it toward downstream-sensitive heads or value directions.

**Proposition.** Freeze a head’s inputs and transitions to one recorded trajectory. Let \(A_t=a_t(I-\beta_t k_tk_t^\top)\), \(E_t\) be the codec residual, and \(P_t\) the actual matched removal. Define

\[
z_{st}(P)=q_s^\top A_s\cdots A_{t+1}(E_t-P_t),\quad t<s.
\]

For each read, write \(U_s=\sum_{t<s}z_{st}(0)\) and \(C_s=\sum_{t<s}z_{st}(P^\mathrm V)\) subtracted from \(U_s\), equivalently \(C_s=\sum_{t<s}q_s^\top A_s\cdots A_{t+1}P_t^\mathrm V\).

V increases accumulated squared read error exactly when

\[
2\sum_s\langle U_s,C_s\rangle < \sum_s\|C_s\|^2.
\]

Proof follows by propagating the affine recurrence from identical initial states and expanding \(\|U_s-C_s\|^2-\|U_s\|^2\). The identity requires neither independent rounding nor a stationary decay. The harness implements these transitions and reads before storage (`h186.py:145–146,340–355`). It makes no claim about a linear downstream network.

**Cheapest test.** On fresh Qwen3.5-9B histories 9–12, use identical exact prefixes, 256 forced steps, both calibrated codecs on the same GPU type, and fractional energy matching. Record R0 inputs once per codec. Replay R0 residuals with frozen transitions and the existing X, V and random removals, holding the original energy target fixed per write. Accumulate the two signed state-error recurrences online, starting at zero. Report per head and history both the existing independent-write energy and the squared accumulated read error over identical within-window read/write pairs. Use the full window for both quantities, eliminating horizon mismatch.

As a control, independently multiply each write’s residual and its removal by the same random sign. Its expected accumulated squared read error equals the independent-write quantity because cross-write products vanish in expectation. Compute that expectation directly. Retain the ordinary live-arm KL contrast as the diagnostic endpoint.

**Prediction and kill.** V should reduce independent-write error under both codecs, increase accumulated error under three-bit encoding, and decrease it under RTN. X should decrease both. If the KL reversal reproduces while accumulated error decreases for V under both codecs, retire the cancellation explanation and investigate downstream sensitivity. If the reversal disappears under matched conditions, retire the codec attribution.

This differs from `tried.md:29` (`wlw1`) by predicting an intervention-induced reversal in propagated readout space, with an exact control removing temporal interactions. It requires diagnostic replay only, with zero serving overhead.

## 4. Decision

Stop at that measurement. No recorded equal-byte head-width pair establishes that cancellation reverses the incumbent’s allocation ordering. A width selector would currently lack the required concrete decision and predictive evidence (`gap.md:23–25,31–34`). If the prediction survives, the next measurement must establish such a reversal under actual mixed widths, including two-bit dither, against HX1017+quad and the published retained-error criterion before proposing an allocator (`user_words.md:144–145`, `CHARTER.md:14–20`).
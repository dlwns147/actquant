## 1. Evidence

**Published.** Shang and Cao find that Mamba-2 state energy concentrates in a bias-like direction, while the output reads a different, low-dimensional subspace. Their BASS+SPAR method halves state dimension across 130M–2.7B checkpoints at an average WikiText-2 perplexity increase of 0.3, versus 1.6 for GHOST. They estimate joint write/read subspaces from calibration. Their experiment concerns truncating stored states, leaving the direction of fresh rounding errors unresolved. [Balanced State Subspaces, Fig. 1 and §§5–6](https://arxiv.org/pdf/2610.36617)

Chen and He derive mixed-precision costs from an observability Gramian, approximated by decay and normalized squared range. Mamba-2 has scalar decay within each head and no delta-rule erasure. Their evaluation includes Nemotron-3-Nano-4B, with row-level allocation for Mamba-2. The approximation makes assumptions about read direction and output normalization that the authors explicitly qualify. [Low-Bit Recurrent States, §§2–4, Eqs. 1–4](https://arxiv.org/pdf/2609.30950)

Yao et al. allocate precision by error magnitude and lifetime, using key-row sensitivity in scale fitting. Their reported evaluations cover Qwen3.8-27B and Kimi-Linear-48B-A3B-Instruct. [STEPQuant, abstract and released method](https://github.com/Dreamer-Toby/STEPQuant)

**Our measurements.** On 40 capped Qwen3.5-4B HX1017 histories, sustained oracle removal at rank 8/128 and 3.2% residual energy recovered 0.0178 nats/token of the full correction’s 0.0205. Oracle minus matched random was +0.0191 [0.0167, 0.0216]. Re-encoding through the real codec preserved the advantage, +0.0159 [0.0138, 0.0181]. Past-query directions failed (`E-0185/results.jsonl:38`).

Crucially, even exact future-read energy misordered allocations. It predicted a larger cost reduction for Wc than W+ (0.0048 versus 0.00013), whereas W+ rescued 33.3 percentage points and Wc was null. All five tested prices failed the plan-level criterion (`E-0185/results.jsonl:41`).

## 2. Gap

**Does the direction of each rounding residual determine its downstream damage in scalar-decay hybrids, even after controlling for residual energy and lifetime?**

BASS establishes directional structure in stored information. Chen and He supply a tractable lifetime-based allocation criterion. Neither result establishes whether two equally energetic errors introduced into the same Mamba-2 head at the same instant have substantially different effects on subsequent predictions.

The answer determines whether a per-head width estimator should retain directional residual statistics or whether scalar exposure is sufficient on these hybrids. The distinction matters because scalar decay removes GDN’s direction-dependent erasure while preserving direction-dependent reads.

**Gain ceiling and noise.** For E-0186 both are unknown (`question.md:3–7`). The historical GDN full-correction reference is 0.0205 [0.0176, 0.0239] nats/token. Its oracle-versus-random interval has half-width approximately 0.00245. These are historical diagnostic scales under a different codec. The attainable equal-memory accuracy gain remains unknown. Forced KL is a mechanism diagnostic only (`CHARTER.md:10–20,54–58`; `user_words.md:129`).

## 3. Hypothesis and decisive measurement

**Hypothesis.** Concentration of future read vectors creates directional sensitivity even without delta-rule erasure. Scalar lifetime alone consequently cannot distinguish the damage of equal-energy perturbations within a head.

Use state orientation \(S\in\mathbb R^{d_k\times d_v}\). Freeze the recorded transitions \(A_j\) and reads \(q_s\). For a residual \(E_t=Q(S_t)-S_t\) stored after the current read, define

\[
g_{t,s}=A_{t+1}^{T}\cdots A_s^{T}q_s,\qquad
\Omega_t=\sum_{s=t+1}^{t+64}g_{t,s}g_{t,s}^{T}.
\]

For Mamba-2, \(A_j=a_jI\). For GDN use the recorded gated delta transition (`E-0185/results/prereg.md:12,37–38,69`).

**Proposition.** With subsequent inputs and transitions fixed and subsequent rounding omitted, the cumulative squared readout perturbation from one residual equals

\[
D_t(E)=\operatorname{tr}(E^T\Omega_t E).
\]

Propagating the residual through the recurrence gives readout perturbation \(E^Tg_{t,s}\). Squaring and summing proves the identity. Equal Frobenius energy implies equal damage for every residual direction iff \(\Omega_t\) is scalar identity, by testing rank-one residuals along its eigenvectors. This establishes the local ordering criterion. Its relevance after repeated rounding and downstream processing requires intervention.

**Strongest rival.** The read spectrum may concentrate while downstream normalization, gating and repeated quantization erase its advantage. E-0185’s failed plan ranking makes this rival credible.

**Cheapest test.** Use the three bf16 models in `question.md:3`, identical symmetric per-head INT4 RTN after every token, and the same 16 fresh development problems. INT4 and sample count are proposed diagnostic settings. Generate model-specific reference histories, replay identical tokens within each model, and use 256 consecutive writes beginning at token 1024 with 64 subsequent reads available. Freeze oracle bases from the uncorrected RTN trajectory.

1. For every head/write report the smallest rank \(r_{80}\) capturing 80% of \(\operatorname{tr}\Omega_t\), its fraction of \(d_k\), and the residual share \(\|P_{80}E_t\|_F^2/\|E_t\|_F^2\).
2. Separately measure actual read-error reduction \(1-D_t(E_t-dE_t)/D_t(E_t)\). This includes the cross term omitted by the earlier manipulation check (`E-0185/results/finding_exp1.md:46–52`).
3. Replay exact state, uncorrected RTN, full removal, oracle removal and seeded Haar-random removal. Match oracle and random correction energy per head/write using the common attainable target and ordered projection procedure (`E-0185/results/prereg.md:66–74`). Apply corrections throughout the window and requantize subsequent writes.
4. Compute paired mean \(\mathrm{KL}(\mathrm{EX}\Vert R)-\mathrm{KL}(\mathrm{EX}\Vert X)\), full-removal recovery, and history-bootstrap 95% intervals separately per model. Report energy matching and duplicate-control numerical noise.

**Prediction and retirement.** Both Mamba hybrids should show positive oracle-minus-random recovery. A nonpositive upper confidence bound on either, despite verified directional read-error reduction and detectable full-removal recovery, kills the shared-mechanism prediction. A failed GDN reference or inadequate precision leaves transfer unresolved.

## 4. Method decision

Stop at this measurement. The existing W+/Wc counterexample rules out promoting raw directional energy to a width cost. A subsequent estimator must correctly order actual equal-byte width exchanges on independent development histories before a prospective accuracy contest. No E-0186 exchange or matched-memory deficit has yet been measured (`question.md:6–7`; `gap.md:14–25`).
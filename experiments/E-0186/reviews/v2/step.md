# E-0186 step for review v2: the amended plan (review v1 all taken) with the ideas round i1 attached; first GPU run = FP histories + 1-history smoke + pilot

Question, design, arms, gates, frozen decision, staging and predictions: results/prereg.md (frozen, code sha in results/prereg_code.sha256;
no GPU output yet). Code: code/h186.py (harness), run186.py (driver), ana186.py (scorer), test186.py (CPU tests 34/34, results/tests/),
mkprompts186.py (prompts batch e). Load check of the three real models (offline, native classes, parity bitwise): results/tests/loadcheck.log.

What changed vs review v1 (all five points taken):
1. Rank fixed at Kr/16 = 8 for all three models (all have read dim 128); r80 descriptive; Xa adaptive-rank secondary; removed energy,
   read share of removed part, exact read-error reduction (with cross term) and KL rescue reported separately.
2. Transported reads: GDN A = a(I - beta k k^T) products; Mamba-2 (prod a) C_s with the real group mapping (granite 1 group / 48 heads,
   nemotron 8 groups / 12 heads each); first consumer verified on tiny models (rel err 1.5e-7). Horizon 64.
3. One common attainable target T per head and write shared by X, R, Xw; scorer gate ENERGY (5 %); corrections stay in the D channel and
   do NOT enter the next re-quantisation (stated); all arms start from one snapshot; gate FLOOR (F vs EX).
4. Pilot qwen + granite, 4 histories each at 4 bit, after a 1-history qwen smoke; expansion rule frozen in prereg.
5. Mamba-2 failure is not read as delta-rule causation; erase-omitted GDN Gramian computed on the same records (descriptive).

Ideas i1 (dispositions logged in log.md, one line each): taken - BASS (Shang & Cao) as the Mamba-2 prior; read-error reduction incl. cross
term; rho_k (H-erase) and V arm (design); ovS / ovV overlaps and per-group statement (outside). Not taken - fold/re-quantise as primary
(E-0185 c1 energy-matching failure), symmetric INT4, K-perp arm, S / P write-time arms (next investigation if ovS >> chance).

Known deviations: simplified harness (no W / KV quant, no dither / PW / HX1017; RTN per read-axis row); prompts are the generator's
programmatic JSON-answer arithmetic families only (DeepScaleR pool is gs15-only and gs15 is off-limits); histories selected by length
(no EOS in 1,344 tokens).

Budget 8 GPU-h: generation ~0.3 GPU-h per model; pilot measured before expansion. What each result changes: see prereg "Reading".


## Ideas round i1 (blind authors' answers)

### decision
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

### design
I have no idea to put forward yet. The evidence supports one specific measurement, which I'd add to the E-0186 harness before building anything.

**Closed to this angle:** every existing method and failed attempt picks the bits per head (GGA+PW, PACE, STEP, HX1017, DB7) or the rounding mode (`tried.md:10`, `:37`). E-0185 added a third choice: which subspace of a write's residual to correct (X, V, R).

## 1. Evidence

**Our records (E-0185, Qwen3.5-4B GatedDeltaNet (GDN), W4 + K3 + quad):**
- Removing the residual along the top 8 of 128 future-read directions (3.2 % of its energy) recovers 0.0178 of 0.0205 windowed KL, which is 87 % of removing all of it. Random directions give −0.0013, and directions that are never read give −0.0000 (`E-0185/results/finding_exp1.md:14-23`).
- The guess you can make at write time, the span of the last 64 queries (V), gives nothing: V−R +0.0001. In layers 20-23 it is harmful (−0.0043), and on the struct stratum too (−0.0054) (`:39-41`, `:61-64`).
- Correction is needed at many writes, not just one: X_W−X_1 = +0.0183 (`:31`).
- No price set at write time ranks the E-0184 equal-byte exchanges correctly (`:93-111`).
- Nothing in the records explains why the recent-query span fails.

**Published:**
- **GDN update** ([2412.06464 Eq. 10](https://arxiv.org/html/2412.06464v3)): `S_t = S_{t−1}(α_t(I − β_t k_t k_tᵀ)) + β_t v_t k_tᵀ`.
- **Mamba-2 update** (same paper, §2.1): `S_t = α_t S_{t−1} + v_t k_tᵀ`. The decay is a scalar and nothing is erased along the key.
- **Error flow that follows (my derivation from Eq. 10):** a stored rounding error E becomes `α E (I − β k kᵀ)` at the next write. In GDN, error along recently written keys is erased by a factor (1−β). In Mamba-2, every direction decays at the same rate α.
- **Read vectors in Mamba-2 are shared across heads.** [BASS, 2610.36617 §3](https://arxiv.org/html/2610.36617) says B and C are shared within a group. The configs give:
  - [Nemotron-Nano-9B-v2](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2/raw/main/config.json): 128 heads, 8 groups, N=128, head_dim 80.
  - [Falcon-H1-7B](https://huggingface.co/tiiuae/Falcon-H1-7B-Instruct/raw/main/config.json): 24 heads, 1 group, N=256.
  - So the read subspace belongs to a group of 16 or 24 heads, not to a single head.
- **Mamba-2 state shape.** BASS Table 1 (pure Mamba-2, 130M-2.7B, fp32, WikiText-2) reports a median effective rank per head of 1.16-1.33. The leading direction carries 87-93 % of the energy and lines up with the mean write (|cos| 0.88-0.95). BASS keeps the balanced write×read subspace (Gramians from B_t and C_t), not the top-energy directions. It has not been tested on hybrids or under quantization.
- **GDN head regimes.** [2602.02195](https://arxiv.org/html/2602.02195v1) finds two kinds of heads in Qwen3-Next: high-rank and low-rank. Pruning the low-rank heads collapses NIAH from 93.8 to 46.9 (Table 1). It does not measure which directions the queries read.

## 2. Gap

**Question:** why does the future-read subspace carry the damage while the span of recent reads does not, and is that tied to the delta rule's erase?

**Why it is open:** E-0185 measured the concentration but did not test any cause. No published work measures how read directions concentrate under state quantization, on either architecture.

**Why it matters for the goal sentence:** a "theory-grounded" width cost needs to know whether the read-direction term comes from the update rule or holds for any linear recurrence. If it comes from the update rule, a price derived on GDN does not carry over to Mamba-2, and an estimate built on the erase can be computed at write time. That second point is the missing piece in E-0185.

**Gain:**
- The measured upper bound on GDN is 0.0178 windowed KL, against a random-arm CI half-width of about 0.002 and an engine floor of 0.0066 (`finding_exp1.md:20,25`).
- The gain in accuracy is unknown.
- On Mamba-2 the gain is unknown. Measuring it is what E-0186 is for.

## 3. Hypothesis

**H-erase (mine).** In GDN, rounding error along keys written since the store is erased at each write by (1−β). Error that survives to be read therefore sits in directions that are read later but were not recently written. Recent queries overlap recent keys, which are already being cleaned. So V removes error the recurrence would have erased anyway, and gains nothing.

Predictions:
- **GDN:**
  - The fraction of residual error energy inside the span of the last 64 keys, divided by the same fraction for a random subspace of equal dimension, is clearly below 1 (depletion ratio ρ_k < 0.7).
  - The oracle top-8 directions overlap the recent-key span less than random directions do.
- **Mamba-2:**
  - ρ_k ≈ 1, because nothing is erased.
  - The group's recent-C span (V) recovers at least half of the oracle effect (V−R ≥ 0.5·(X−R)).
  - Within a group, every head has the same rank for 80 % read energy, because the read subspace belongs to the group.

**Rival (generic content switching).** In long reasoning, future reads move to new subspaces whatever the update rule is. That alone makes reads concentrated and makes recent reads a poor predictor. It predicts V fails on Mamba-2 too (V−R ≈ 0), and ρ_k ≈ 1 on GDN.

**Cheapest test that separates them.** Add three things to the E-0186 harness:
1. For each head and each write in the window, ρ_k: the share of residual energy in the span of the last 64 k (GDN) or B (Mamba-2), divided by 64/N.
2. A V arm on each Mamba-2 model, built from the group's last 64 C vectors, energy-matched to X and R as in E-0185.
3. An arm K⊥: the top-8 future-read directions after projecting out the recent-key span. This is still an oracle, but it is the part H-erase says carries the damage.

The GDN reference has to rerun X, R and V in the same simplified harness (bf16, RTN every token), because E-0185 used W4 + K3 + quad.

**What kills H-erase:**
- On GDN, ρ_k ≥ 0.9 with a CI that excludes 0.7; **or**
- On Mamba-2, V−R is within noise of 0 while X−R stays resolved (the rival's pattern); **or**
- On GDN, K⊥ recovers less than 0.7 of X.

Cost: projections and one more energy-matched arm per window on traces the harness already runs, so a few percent on top of E-0186.

This does not explain why V is harmful in layers 20-23. H-erase predicts V does nothing there, not damage. That stays open; the cross term flagged at `finding_exp1.md:46-50` is a candidate.

## 4. Idea

None for now. An idea is allowed only with a concrete case from the records where the existing method chooses x and the new one chooses y. The records do not store keys per write, so I can't build that case.

If the test supports H-erase on GDN, the next step would be a change to what is stored, not to the width. Each head's state would be stored in a basis that tracks the span of recent keys. That span is cheap to store, since the delta rule will erase error there. The bytes saved would go to its complement, at equal bytes per head. The width per head would stay HX1017's.

It is the nearest relative of [BASS](https://arxiv.org/html/2610.36617), which keeps a fixed basis from calibration Gramians. The difference: the basis would follow the erase online, rather than being fixed offline. It would also be close to closed idea G-0172 (fixed key basis plus a ring of recent off-subspace writes; `tried.md:13`). E-0141 found slow heads want permanent rank. What would be new is ranking directions by whether the delta rule erases them, not by how recent they are. Whether the per-step basis update is hardware-friendly (a rank-64 projection per head per token) would need to be measured against D-151's 6,000 tok/s.

Sources:
- [Gated Delta Networks, arXiv 2412.06464 (HTML v3)](https://arxiv.org/html/2412.06464v3)
- [BASS: Balanced State Subspaces for Mamba-2 State Compression, arXiv 2610.36617](https://arxiv.org/html/2610.36617)
- [State Rank Dynamics in Linear Attention LLMs, arXiv 2602.02195](https://arxiv.org/html/2602.02195v1)
- [NVIDIA-Nemotron-Nano-9B-v2 config](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2/raw/main/config.json)
- [Falcon-H1-7B-Instruct config](https://huggingface.co/tiiuae/Falcon-H1-7B-Instruct/raw/main/config.json)


### outside
## 1. Evidence

**Closed quantity:** the per-head state width. Nothing below outputs a width.

**Our records (Qwen3.5-4B GDN, HX1017 + quad):**
- Removing the oracle top-8-of-128 future-read component of each write residual (3.2 % of its energy) recovers dKL 0.0178 of F's 0.0205, i.e. 87 %. Equal-energy random gives −0.0013 and unread directions −0.0000 (`E-0185/results/finding_exp1.md:10-18`).
- The only write-time estimate tested by removal is V, the top-8 subspace of the last 64 queries. It gives −0.0012 [−0.0042, 0.0021] on math and is harmful on struct, −0.0079 (`finding_exp1.md:19, 62`).
- Exact state on all layers vs deployed: +8.3 pp [4.0, 12.6] accuracy on 350 dev items (`E-0185/results/dev_verdict.json:84-88`).
- The E-0186 plan reads a Mamba-2 null as "GDN-specific (state erase/delta rule)" (`E-0186/plan.md:12`).

**Published:**
- Gated DeltaNet ([arXiv 2412.06464v3](https://arxiv.org/html/2412.06464v3), Eq. 10, §3.4): S_t = S_{t-1}·α_t(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ, read o = S q, with "L2 normalization applied to q, k".
- Mamba-2 reference code ([mamba2.py](https://raw.githubusercontent.com/state-spaces/mamba/main/mamba_ssm/modules/mamba2.py)): defaults `d_state=128, headdim=64, ngroups=1`. Update is `ssm_state*dA + einsum("bh,bn,bhp->bhpn", dt, B, x)`; read is `einsum("bhpn,bn->bhp", ssm_state, C)`. B and C carry no head index, have no normalisation, and there is no erase term.
- "Low-Bit Recurrent States in Hybrid Language Models" ([arXiv 2609.30950v1](https://arxiv.org/html/2609.30950v1), §2 Prop. 1, Eq. 2-3): observability-Gramian weight Γ_i from future queries, but the practical weight drops ρ_i = E[q_i²] by assuming uniform query energy. Read concentration is not measured. On Nemotron-3-Nano-4B (Mamba-2) at 2 bits it gives +0.306 excess NLL and nine quantizers beat it (§5); the paper leaves this unexplained.
- ReplaySSM ([arXiv 2610.13778](https://arxiv.org/abs/2610.13778), abstract only): a low-precision checkpoint serves reads and a higher-precision one serves recurrence, on Mamba-2 and GDN. No read-direction analysis.
- Outside source, Guo et al., ICML 2020 ([arXiv 1908.10396](https://ar5iv.labs.arxiv.org/html/1908.10396)): stored vectors x_i are quantized before the queries are known. With loss E_q[w(⟨q,x⟩)·⟨q, x−x̃⟩²] and w non-decreasing, Thm 3.2-3.3 give loss = h_∥‖r_∥‖² + h_⊥‖r_⊥‖² with h_∥ ≥ h_⊥. Thm 3.4: η/(d−1) → (T/‖x‖)²/(1−(T/‖x‖)²). The damaging residual is the part parallel to the stored vector itself, found without any query.

## 2. Gap

**Open question:** is the damaging read component predictable at write time from the stored state alone, in both GDN and Mamba-2?

**Why it is open:**
- E-0185 tested one causal basis (past queries) and it failed. The state's own row space was never an arm; a grep of `knowledge/graveyard.jsonl` for singular / row space / anisotropic returns nothing.
- 2609.30950 assumes uniform read energy and fails unexplained on Mamba-2.
- In Mamba-2, C_t is shared by all heads of a layer, so Ω_t = Σ C Cᵀ is identical across heads. "Rank for 80 % read energy per head" is therefore a per-layer number there. A GDN-vs-Mamba-2 difference in Exp A may be this indexing artefact, not the delta rule.

**Gain:**
- Upper bound in KL: X = 0.0178 per step against a paired CI half-width of about 0.003 (`finding_exp1.md:15`).
- Upper bound in accuracy: +8.3 pp for exact state. The share reachable by a write-time basis is unknown.
- On Mamba-2: unknown.

## 3. Hypothesis

**H (content-aligned reads).** A state row s_i (a vector over the key / N axis) is a stored datapoint, and a read is an inner product with a later query. Reads that move the output are the high-score ones, and these lie near the rows' own span. So future-read energy concentrates on the top right-singular subspace U_S(t) of the current state.

H predicts three things:
- **(a) GDN:** overlap of U_S with the oracle basis X is far above V's overlap and above chance (8/128 = 0.0625).
- **(b) Mamba-2:** X − R > 0 as well, with X/F rising across layers with the alignment A = tr(P_S Ω)/tr(Ω). This alignment is learned, since B and C are separate unnormalised projections; it is not forced as in GDN, where k and q are both normalised.
- **(c) Recent queries fail** because they describe what was just retrieved, not what is stored.

**Strongest rival (`plan.md:12`): the delta-rule erase.** I − βkkᵀ clears error along rewritten keys, so only GDN leaves a thin surviving read-visible residual. It predicts no X − R effect in Mamba-2 at any A, and no special role for U_S in GDN.

**Second rival: static low-rank query statistics.** A fixed pooled-read basis would then capture what X does.

**Cheapest test:**
- CPU, on the recorded E-0185 histories (states and the 64 future reads are already dumped for Exp 1). Per head and write, compute ‖U_Bᵀ U_X‖²_F / 8 for B ∈ {U_S, V, static pooled-read top-8}.
- In E-0186 Exp A, dump the same three overlaps per layer for Mamba-2 at no extra forward passes.

**Kills H:** in GDN, overlap(U_S) ≤ overlap(V), or within twice chance. Or, in Mamba-2, X − R > 0 in layers where A is at chance.

## 4. Idea (one; conditional on the overlap check)

**Name:** content-parallel removal arm S.

**Cause:** the future-read direction is where the stored rows point ([arXiv 1908.10396](https://ar5iv.labs.arxiv.org/html/1908.10396), Thm 3.2-3.4).

**Decision changed:** which residual component is protected at each write.

**Concrete case** (`finding_exp1.md:19`): the existing causal method picks V = top-8 of the last 64 queries and gets dKL −0.0012 against the oracle's 0.0178. Arm S picks the top-8 right-singular vectors of the exact pre-encode state of that head and removes the residual's projection on it, energy-matched to 3.2 % exactly as X is. The two differ whenever the last 64 queries do not span the stored keys. That V carries no effect while X does shows this happens on these histories.

**Build:** two arms.
- **S:** rank-8 state-subspace removal, as above.
- **P:** per-row ScaNN form, r_∥,i = ⟨e_i, s_i⟩ s_i / ‖s_i‖². Report its removed energy, with its own equal-energy random control.
- Run both in Exp B for the GDN reference and both Mamba-2 models, forced and paired with R0 / EX / F / X / R, on the same KL readout.

**Cost:**
- Forced test: two more arms; about +2 of the 8 GPU-h is my estimate, not a measured figure.
- Run time if later made a codec: P needs one dot product and one axpy per state row per write, with bytes unchanged. S needs a per-head subspace iteration, likely not hardware-friendly, so P is the deployable form. The tok/s effect is unmeasured, and G-97 requires it be reported.

**Prediction:**
- Incumbent V: −0.0012 (math), −0.0079 (struct), from the record.
- S and P: unknown; measure the overlap first. If overlap(U_S, X) = ρ, I expect S ≈ ρ·X as a first-order reading, not a derived law.

**Retired by:** S − R CI includes 0 in GDN, or S < 0.5·X (the prereg's adequacy rule for V, `E-0185/results/prereg.md:89`).

**Simplest control that would give the same gain if the cause is wrong:** the static pooled-read top-8 basis. If it equals S, the effect is fixed query statistics, not content alignment.

**Nearest published, by decision:**
- 2609.30950 Eq. 3 decides a per-channel distortion weight from decay and erasure with uniform read energy. Arm S weights the residual by its alignment with the stored rows at that write.
- STEPQuant's static omega (`prereg.md:39-40`; not opened here) is a fixed per-channel E[g²]; it scored 0.919 against the oracle head ranking but was never a removal arm.

**Against `tried.md`:**
- G-0172 (fixed key basis r = 16 + ring) stores a static low-rank state and moves bytes. Arm S stores nothing new, and its basis is recomputed from the live state.
- The causal arms that failed in E-0185 used queries; this uses content.

**Design remark for Exp A, whichever hypothesis holds:**
- On Mamba-2, report read rank per layer and state the chance level r/N from each model's own `d_state`. Otherwise the 80 % rank is not comparable to the GDN per-head number.
- Residual share read still differs per head through the scalar decay, so keep that per head.


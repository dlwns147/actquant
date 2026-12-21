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

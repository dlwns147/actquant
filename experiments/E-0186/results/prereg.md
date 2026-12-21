# E-0186 pre-registration v3 (frozen 2026-12-22 before any pilot output under it; v2 = prereg_v2.md, v1 = prereg_v1.md; code sha256 in results/prereg_code.sha256)

## Changes from v2 (each logged in log.md before its output)
1. Mamba-2 arm: granite replaced by NVIDIA-Nemotron-3-Nano-4B-BF16 (coordinator 12-21; granite histories were loops).
2. Histories: multi-turn, both models (frozen rule in log.md 12-21 23:27; r16 qwen, r17 nemotron, 24 each). t_b = first assistant token at
   generated index >= 1024 (moved if needed, recorded); inserted user-turn tokens in the window are teacher-forced and scored like the rest.
3. EXACT pre-window history (coordinator 12-22, option b): the prompt state and every write before t_b are NOT quantised
   (run186.py --prefix_bits 0); RTN starts at the first window write. Reason: a quantised prefix makes EX width-dependent
   (nemotron start-state energy +26 % at 8 bit), which confounds the window question. Pre-window fragility is a separate descriptive finding.
4. Width per model by the frozen calibration rule (history 4, R0/EX, 256 steps, band [0.0105, 0.042]; amendment 12-22: candidates
   {6,7,8,9}, fallback = closest to 0.021 within 0.4x-2.5x flagged 'band edge'):
   - qwen: 7 bit (KL 0.0272, in band).
   - nemotron: none of 6/7/8/9 bit (8.58 / 1.74 / 0.130 / 0.077) within 0.4x-2.5x. AMENDMENT (coordinator 12-22, frozen in log.md before
     output): 10 bit measured -> 0.0222 (1.06x, in band) -> nemotron width = 10 bit. No further width searches.
   - Descriptive addition: per-segment X/F and (X-R)/F over window steps 1-64, 65-128, 129-256 (code/seg186.py, paired bootstrap over histories).
5. Pilot: histories 0-3 per model, all arms (R0, EX, F, X, R, Xw, V, Xa), at the model's width, W = 256, exact pre-window history.
   Qwen first. QWEN PASS (positive control) = the frozen v2 verdict SUPPORTED at its width (gates PAR / FLOOR / ENERGY / DEN pass,
   rel = mean dKL_X / mean dKL_F >= 0.5, X - R paired bootstrap CI lower > 0). Nemotron runs only after a qwen pass AND a nemotron width.
   After the pilot: report and stop (expansion is the coordinator's call).
6. Widths replace v2's 'primary 4 bit / 2 bit replication'; the 4-bit pilot (prereg v2, quantised prefix) stays as a record only.

Everything else (harness, arms, rank 8, shared energy target, transported reads, scorer ana186.py, gates, verdict, decision table,
Exp A descriptives) is unchanged from v2 below.

---
# E-0186 pre-registration v2 (frozen before any E-0186 GPU output; reviews v1 and v2 taken; ideas i1 read; code sha256 in results/prereg_code.sha256; v1 = prereg_v1.md, superseded, no output existed)

Question: is the E-0185 mechanism (the per-write state-quantisation residual damages the output mainly through its component in the
FUTURE-read subspace; removing that small part of its energy at every write recovers most forced-window KL, equal-energy random does not)
specific to GatedDeltaNet, or does it hold in Mamba-2 hybrids?

## Models (bf16, transformers 5.26 native classes, HF_HUB_OFFLINE=1, no trust_remote_code; load + parity checked on CPU)
| key | model | recurrent layers | heads | read dim Kr | value dim | read-vector sharing |
|---|---|---|---|---|---|---|
| qwen (GDN reference) | Qwen3.5-4B | 24 GDN | 32 v-heads (16 k-heads) | K = 128 | 128 | q per k-head |
| granite | granite-4.0-h-1b-base | 36 Mamba-2 | 48 | N = 128 | P = 64 | C shared by all 48 heads (1 group) |
| nemotron | NVIDIA-Nemotron-3-Nano-4B-BF16 | 21 Mamba-2 | 96 | N = 128 | P = 80 | C shared within 8 groups of 12 heads |

## Harness (code/h186.py, run186.py; simplified, NOT the deployed engine; stated deviations)
- W and attention KV unquantised; conv states unquantised; every recurrent state fake-quantised after every write by per-(head, read-axis
  index) asymmetric min-max RTN over the value axis (common layout S [Kr, V], read o = S^T g). No dither, no PW queue, no HX1017 plan
  (deviation from E-0185's deployed codec). State kept in fp32 (the HF cache dtype); reads as HF (GDN fp32; Mamba-2 bf16 bmm).
- Step order = HF's torch reference: S'_t = A_t S_{t-1} + W_t, the read of step t uses the exact S'_t, the stored state is Q(S'_t).
  Residual E_t = Q(S'_t) - S'_t; first consumer step t+1 (verified on tiny models: perturbing a stored state by E changes the layer's
  reads at s > t by exactly E^T g_{t,s}, rel. err 1.5e-7, all three architectures).
- Transported reads (review point 2): GDN g_{t,s} = A_{t+1} ... A_s q_s, A = a (I - beta k k^T) (q, k l2-normed, q scaled K^-1/2);
  Mamba-2 g_{t,s} = (prod_{u=t+1..s} a_u) C_s, a = exp(dt A_h), C of the head's group. Horizon 64 reads (E-0185). Omega_t = sum_s g g^T
  from the R0 RECORD pass of the same history (oracle; diagnosis only).
- Removal channel (E-0185 decision C, idealised linear): S_arm = S_codec + D, D fp32 outside the codec, D <- A_t D (each row's own A),
  D <- D - dE_t at window writes. Corrections do NOT enter the codec's re-quantisation (statement for review point 3); F (dE = E)
  reproduces EX by superposition (tiny models: KL(EX||F) <= 5e-16).
- Histories: prompts batch e (results/prompts_e, sha a3f26ad1...: the programmatic JSON-answer arithmetic families of the E-0185 / E-0182
  generator, tag e seed 1857; deviation: its DeepScaleR half lives only on gs15, not used). FP bf16 native generation, T = 0.6, top_p 0.95,
  per model (qwen / nemotron chat template, thinking on by default; granite base: "Question: ... Answer: Let us think step by step.").
  A history is usable iff no EOS within its first 1,344 generated tokens; usable histories in item order. Prompt prefilled natively
  (chunk path), its final state quantised once; then one quantised write per generated token.
- Per history and width b: prefix steps 0..1023 (R0, batch 1) -> snapshot; parity (first history of each job: hook-off == native HF,
  bitwise, 8 steps); record pass R0 steps 1024..1343 (reads); arms pass from the same snapshot (all rows identical at t_b = 1024),
  batch rows R0, EX, F, X, R, Xw, V, Xa; window writes 1024..1279 (W = 256); KL(EX || row) over the logits of steps 1025..1280.

## Arms (rank r = Kr / 16 = 8 for all three models, FIXED: review point 1)
- R0 quantised, no removal. EX no quantisation from t_b. F removes all of E_t.
- X: top-8 eigenvectors of Omega_t. Xw: 8 random directions in the null space of the 64 future reads (unread within the horizon).
  R: 8 random orthonormal directions. ONE per-head per-write energy target shared by X, R, Xw (review point 3):
  T = min over the three rows of min((r / Kr) ||E_row||^2, energy of E_row in that row's basis); each removes exactly T (ordered projection,
  hook185 matched_removal). Achieved energy is checked by the scorer.
- Secondary (not in the verdict): V = top-8 of the head's last 64 raw reads (causal: q, or the group's C), target T (shortfall recorded);
  Xa = full projection on the top-r80 eigenvectors (adaptive rank, unmatched; review point 1).
- Descriptive, no extra forwards (review v2): at every window write the UNTRUNCATED rank-8 projections of the R0 residual onto X, R and Xw
  (removed energy share and exact read-error reduction), so the rank and the common energy cap are separable. Xa vs X is NOT a rank test
  (Xa changes rank and budget together).
- Reported separately per arm (review point 1): removed residual energy share, share of read energy carried by the removed part
  (sum ||dE^T g||^2 / sum ||E^T g||^2), exact read-error reduction 1 - sum ||(E - dE)^T g||^2 / sum ||E^T g||^2, KL rescue.

## Readout and frozen decision (code/ana186.py)
dKL(arm) = KL(EX||R0) - KL(EX||arm), mean over the window per history; paired bootstrap over histories (10,000, rng 0, 95 % percentile).
Gates per model x width: PAR (parity bitwise), FLOOR (mean KL(EX||F) <= 0.05 mean KL(EX||R0)), ENERGY (X, R, Xw removed / target within
5 %, max / min removed across them <= 1.05), DEN (dKL_F CI lower > 0).
**Verdict per model x width: SUPPORTED iff gates pass, rel = mean dKL_X / mean dKL_F >= 0.5 and X - R CI lower > 0; NOT_SUPPORTED iff the
gates pass and that fails; INCONCLUSIVE iff a gate fails.** Primary width 4 bit; 2 bit a replication.
Reading (review table + point 5): qwen and both Mamba-2 SUPPORTED -> the read-direction mechanism is shared by GDN and Mamba-2 (a
transported-read model with a separate downstream sensitivity term is the next step); a Mamba-2 model NOT_SUPPORTED with concentrated reads
(Exp A r80 / Kr low) -> look at requantisation / downstream sensitivity, NOT read as delta-rule causation (architecture, weights, read
geometry and codec response all change together); Mamba-2 NOT_SUPPORTED but Xa succeeds -> geometry generalises, cheap low rank does not;
qwen fails or DEN fails -> the harness does not transfer; no cross-model reading.

## Exp A (descriptive, R0 row, every 4th window write, per head; no decision)
r80 = rank for 80 % of tr Omega (and r80 / Kr; Mamba-2: chance and group structure stated, Omega differs across a group's heads only
through the decays), residual share in the top-8 (ev_r), alignment = sum ||E^T g||^2 / (||E||^2 tr Omega / Kr), mean decay a over the
horizon, top-1 eigen share; GDN only meaningful: the same with the erase factor omitted (review point 5; concentration only, not causal).
From ideas i1: rho_k = share of E in the span of the last 64 written keys (GDN k; Mamba-2 B) / (that span's dim / Kr) (design angle);
overlap of the oracle X with the state's own top-8 left singular subspace (ovS) and with V (ovV), chance 8 / 128 (outside angle).

## Pilot decision table (review v2, adopted)
| pilot observation | next |
|---|---|
| X reduces read error and rescues KL substantially more than R | transfer plausible; priority = explaining the E-0185 W+/Wc allocation reversal before any width expansion |
| X reduces read error substantially but KL barely improves | downstream sensitivity / propagation |
| X removes little read error although reads are concentrated | check the energy cap (uncapped rank-8 diagnostic) before attributing failure to the architecture |
After the 4-history pilot (qwen + granite, 4 bit) the run STOPS and is reported; expansion to nemotron, 24 histories or 2 bit is the
coordinator's decision, not automatic (the expansion rule below is my recommendation only).

## Staging (review point 4)
Pilot: qwen + granite, histories 0-3 each, 4 bit (1-history smoke on qwen first). Recommended expansion to 24 histories per model, nemotron, and 2 bit
only if, in the pilot, qwen passes PAR / FLOOR / ENERGY with dKL_F > 0 in every history and X - R mean > 0, and granite passes PAR /
FLOOR / ENERGY with dKL_F > 0 in at least 3 of 4 histories. The pilot histories are the first 4 of the 24 (same code, rule frozen now).
Budget 8 GPU-h; throughput measured in the pilot decides how much of 24 x 3 models x 2 widths fits.

## Predictions (mine, before output)
- qwen (positive control): SUPPORTED at 4 bit; rel in [0.6, 0.95].
- Mamba-2 (granite, nemotron): SUPPORTED. Nearest prior: Shang & Cao (BASS, arXiv 2610.36617) find Mamba-2 state energy in a bias-like
  direction while the output reads a different low-dimensional subspace; with C shared across a group and scalar decay, Omega should be
  concentrated (r80 / Kr <= 0.15, below qwen's), and row-wise RTN spreads residual energy over all read-axis rows, so a few % of E carries
  most read error, as in GDN.
- Design angle (H-erase) descriptive predictions: rho_k < 0.7 in qwen, ~1 in Mamba-2; V - R >= 0.5 (X - R) in Mamba-2 (no erase), ~0 in qwen.

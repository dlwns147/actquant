# Addendum C (frozen 2026-12-22, BEFORE any output on histories 9-12): does past-read removal V destroy cancellation between writes?
Source: ideas i2 (Codex, decision angle), taken by the coordinator. Observation: on qwen9 V lowers the independent per-write read error by about the
same share under both codecs (0.317 RTN 8 bit, 0.330 hx 3 bit), yet rescues KL under RTN (V/F +0.84) and harms under hx (V/F -2.40). That read
error squares every write separately, so it cannot see writes cancelling each other in a read.
Hypothesis: under hx successive residuals partly cancel in readout space and V removes the cancelling part. Rival: V lowers the accumulated error
under both codecs, but what it leaves falls on heads / value directions the output is more sensitive to.

What differs / what is the same between the two arms of the comparison
- Same: model (qwen9, bf16), histories 9-12 (fresh: never run in any arm), exact pre-window history, 256 forced steps, all 8 rows, rank 8, bases,
  exact fractional energy matching (--frac_match, now also under RTN), GPU type (L40S), code, scorer.
- Differs: the codec AS A BUNDLE: RTN 8 bit (per read-axis row min-max, asymmetric) vs hx 3 bit (rank-1 scale, symmetric, 8-slot fp8 queue; no dither at
  3 bit). A difference is credited to the bundle, not to width, scale structure or queue.
- Not comparable one to one with the earlier pilots: A ran RTN without --frac_match; B2 ran hx on RTXPro6000.

Measured (code/accum186.py, run186 --accum; default off, outputs without the flag unchanged). Per GDN layer and head, zero at t_b, on the R0 row's
own transitions A_t, queries q_t and residuals E_t:
  U <- A U + E;  C_m <- A C_m + P_m(E), m in {X, V, R};  read of step s = n0+1 .. n0+256 before its write: acc_0 = ||q^T A U||^2, acc_m = ||q^T A (U - C_m)||^2.
  P_m = the live arm's matched removal on the R0 residual, one target per head and write T = min(rho ||E||^2, attainable by X, R, Xw) (the live rule).
  V can fall short of T (removed / target 0.92-0.94 in the earlier pilots), as in the live arm; reported, not corrected.
Independent-write counterpart, identical (read, write) pairs, full window: sum_t ||q_s^T A_s .. A_{t+1} (E_t - P_m(E_t))||^2, computed EXACTLY by the second
moment M <- A M A^T + (E - P)(E - P)^T, read q^T M q (primary, ind_*). Control (sgn_*): the same recursions with one random sign per (write, layer, head),
the same for residual and removal, 8 replicas; NOT scored. Variance check: one replica's relative sd of the sum is 0.6 % on synthetic heads but 9 % (RTN) and
41 % (hx) on the real qwen9 CPU smoke, i.e. 14 % standard error for hx with 8 and 10 % with 16 replicas: too noisy to score. Hence the exact form (added by
the builder; no sampling error, cheaper). It equals the mean over all 2^T sign patterns (test C2); on the smoke sgn / ind averages 1.00 / 0.99 over the 768 heads.
Also: the live rows' own accumulated effective state error, G_i <- A_i G_i + E_i - dE_i, read with the row's query (= effective state minus an
exact shadow driven by that row's inputs), relative to live R0. Descriptive.
Quantities per codec (code/ana186c.py; paired bootstrap over histories, 10,000, rng 0, ratio of history means): coherence acc_0 / ind_0 (< 1 = cancellation);
relative change of acc and of ind under V, X, R (sum over layers and heads = the scored value; also median head, per layer, reads 1-64 / 65-128 / 129-256);
live KL V/F and X/F from the frozen ana186.
Sums over heads weigh a head by the size of its read error, NOT by the output's sensitivity to it. Few heads carry the sum: in the smoke one head (layer 0,
head 5) held 31 % (RTN) and 67 % (hx) of it. So the layer mean (each layer's relative change, layers equal) and the median head are printed beside the
sum; the sum stays the scored value, but if V's acc change under hx has the opposite sign in the layer mean or the median head, the reading is reported as
"carried by few heads" with the top head named.

Frozen readings (on V; "up" = CI lower > 0, "down" = CI upper < 0; coded in ana186c.reading, tested):
- Gates, both codecs: ana186's PAR, FLOOR, ENERGY, DEN; replay X and R removed / target within 5 %; live R0 == acc_0 within 1e-3; all four histories
  present under both codecs. A failed gate -> UNRESOLVED (gate).
- KL reversal REPRODUCES iff V/F is down under hx and up under RTN. It is ABSENT iff the two point estimates do not have the signs hx < 0 < RTN.
- CANCELLATION SUPPORTED iff the reversal reproduces and V: acc up and ind down under hx, acc down and ind down under RTN.
- CANCELLATION RETIRED iff the reversal reproduces and V's acc is down under both. Next then: downstream sensitivity.
- CODEC ATTRIBUTION RETIRED iff the reversal is absent.
- UNRESOLVED otherwise (including right signs with a CI across 0).
Wording: "V destroys cancellation" is said only if hx coherence is also < 1 (CI). SUPPORTED with coherence >= 1 is worded "V makes the accumulated error larger
although each write's own error is smaller", since the residuals then did not cancel on net before V.
Predictions (Codex's): V ind down under both; V acc up under hx, down under RTN; X acc down under both. n = 4: the bootstrap interval is close to the
range of the histories; one model, one width per codec, forced KL only. No further history or variant is added to this question after the output.
CPU checks before freezing (gs14 container, no GPU): results/tests/test186c.txt (20 / 20), test186 37 / 37, test186b 5 / 5, testfrac186 PASS.
Real-weight CPU smoke (qwen9, a Qwen3.5-4B calibration history, 64 prefix tokens, 16 window steps; plumbing only): both codecs run, live R0 = acc_0, F = EX = 0,
removed / target X, R 1.000, V 0.94 / 0.93. Seen there: KL per arm and the sign-control ratios; accumulated V / X / R changes were not looked at.

---
# Addendum B2 (frozen 2026-12-22 19:0x, AFTER the B pilot output, BEFORE any output on histories 5-8)
B pilot (qwen9, hx 3 bit, histories 0-3): INCONCLUSIVE by the frozen rule and it stays so. X/F 0.885 [0.835, 0.921], X-R +0.0173 [0.0146,
0.0224], but gate ENERGY failed: removed / target X 0.998, R 0.953, Xw 0.947 (limit 0.95).
Likely cause: matched_removal fills the target by whole value columns; a few heavy columns of the codec residual make that rounding fall short.
code/testfrac186.py reproduces the size on synthetic heavy columns (0.950; light columns 1.000). Not shown on the real residual.
Fix: --frac_match scales the boundary column so removed = target (synthetic 1.0000 for both); default off, so A and the 4B path are unchanged.
Confirmation run: qwen9, hx 3 bit (width kept), FRESH histories 5-8, all rows, --frac_match, same scorer, gates and verdict rule. Scored alone,
never pooled with 0-3. Histories 0-3 are not rerun. Whatever the verdict, no further variant of this gate. Route: RTXPro6000, code dir code_b2.
Prediction: gates pass, SUPPORTED, X/F in [0.80, 0.95].

---
# E-0186 pre-registration ADDENDA A and B (frozen 2026-12-22 before any 9B or deployed-codec output; user request 12-22 via the coordinator).
# v3 (below) is unchanged and stays the protocol; code sha256 now in results/prereg_code.sha256 (v3's list kept as prereg_code_v3.sha256).

## Addendum A: the v3 RTN protocol on two 9B hybrids
Models (bf16, transformers 5.26 native classes, use_kernels=False, HF_HUB_OFFLINE=1, no trust_remote_code). Load check 12-22 (gs14 container
aqrl_e186, CPU, logs/loadcheck_9b.log): hook-off == native bitwise for 3 decode steps on a real prompt, both models.
| key | model | recurrent layers | heads | read dim Kr | value dim | read-vector sharing | bf16 weights |
|---|---|---|---|---|---|---|---|
| qwen9 | Qwen3.5-9B (GDN; 32 layers, 1 in 4 full attention) | 24 GDN | 32 v-heads (16 k-heads) | K = 128 | 128 | q per k-head | 18.8 GB (9.41 B params, incl. vision tower) |
| nemotron9 | NVIDIA-Nemotron-Nano-9B-v2 (Mamba-2; 56 layers: 27 M, 4 attention, 25 MLP) | 27 Mamba-2 | 128 | N = 128 | P = 80 | C shared within 8 groups of 16 heads | 17.8 GB (8.89 B) |
State dtype fp32 in the HF cache (qwen9 [1, 32, 128, 128]; nemotron9 [1, 128, 80, 128]). Memory: weights + 8-row arms batch (states, D, bases,
caches) is estimated < 30 GB, so one L40S (46 GB) holds the pilot batch unchanged (8 rows); every run now records peak_mem_gb.
Code changes (no change to the 4B path; test186.py 37/37 on CPU after the change): run186.MODELS += qwen9, nemotron9; qwen* load via
AutoModelForImageTextToText as qwen; turn_insert strips the closing EOS also when the template puts whitespace before it (nemotron9's template
closes a turn with '\n<SPECIAL_12>\n'; for qwen / qwen9 / nemotron 4B the insert is byte-identical to before, checked); slurm186.sbatch mounts
the two 9B models; gs14 container aqrl_e186 recreated with the same image / binds plus the two 9B dirs bound read-only from /SSD/huggingface
(no copy).
Protocol = v3 exactly, per model: (1) histories: 24 multi-turn conversations generated by the model itself with the frozen rule
(run186 gen_mt, batch e prompts, T 0.6, top-p 0.95, thinking on by the template default, t_b = first assistant token at generated index >= 1024);
(2) calibration: history 4, rows R0 / EX, W = 256, exact pre-window history (--prefix_bits 0), per-row RTN widths {6, 7, 8, 9, 10} for BOTH
models (the amended candidate set incl. 10); width = the in-band one ([0.0105, 0.042] nats/step) closest to 0.021 in |log ratio|; FALLBACK if
none in band: closest within [0.0084, 0.0525], flagged 'band edge' in every report; none -> report, NO pilot for that model, no further width
search; (3) pilot: histories 0-3, all rows (R0, EX, F, X, R, Xw, V, Xa), rank 8, the model's width; scored by the frozen ana186.py (gates PAR /
FLOOR / ENERGY / DEN; SUPPORTED iff gates pass, rel = mean dKL_X / mean dKL_F >= 0.5 and X - R CI lower > 0; NOT_SUPPORTED iff gates pass and
not; INCONCLUSIVE iff a gate fails) + seg186.py (descriptive per-segment X/F). Order per model: histories -> calibration -> pilot (pilot only
if the calibration picks a width). The two models are independent (the 4B qwen positive control already passed in this harness); no
cross-model gate. After the pilots: report and stop.
Predictions (mine, before output): both SUPPORTED, X/F in [0.6, 0.95]; widths: qwen9 7 or 8 bit, nemotron9 >= 2 bits above qwen9 (as 4B: 7 vs 10).
Deviations / caveats stated now: one route per model (gs14 or Slurm L40S; bf16 batch numerics are not compared across routes); n = 4.
Not built: Qwen3.6-35B-A3B (~70 GB bf16) and Nemotron-3-Nano-30B-A3B (~63 GB bf16) exceed one L40S; they need one >= 80 GB GPU (RTXPro6000
96 GB, A100-80GB, H200) or a 2-GPU device_map split, a hook check on their MoE layer classes, and the tf5 torch MoE path is slow (no kernels).

## Addendum B: the E-0185 deployed-style codec in place of RTN (frozen separately from A, before any output under it)
Codec (code/codec186.py, REUSED code, CPU-checked by code/test186b.py, 5 / 5 pass): stored matrix O re-encoded at every write by E-0067
statecodecs.fit_codes (verbatim; rank-1 scale = row factor per read-axis row x column scale per value column, fp16 scales, symmetric levels,
one weighted LS refit; width-2 heads: row factor per 32-column group, levels {-3,-1,1,3}) with the E-0170 quad SUBTRACTIVE dither on width-2
heads (dithlib170 from E-0180, byte copy; key = (layer, head, i, j)), plus the 8-slot fp8 e4m3 PW queue (key factor beta k and value v, amax/448
fp32 scales; key factors transported by A and re-rounded each write; the oldest entry rolls into O before the encode) = E-0187 replay187 'HX'
layout. Checks: B1 fit == E-0067 statecodecs.fit_codes bitwise (statequant stubbed, only its _half used = the engine's _half); B2 HX write ==
replay187 run_chunk 'HX' bitwise at every encode (12 writes, widths 2/3/4/6/8, real dither keys, random fp8 queue boundary); B3 tiny Qwen3.5
(K = V = 128) in run_history at 4 / 3 / 2 bit: parity bitwise, KL(EX||F) <= 5e-16, ENERGY removed/target 0.999-1.001.
Bit equality with the E-0185 GPU engine itself is NOT checkable on CPU: the engine is a Triton kernel, its HX1017 plan file lives on gs15
(not to be used), and E-0187 measured that this torch reference differs from the engine at ties (fit: 35 / 2,872 codec events; fp8 cast:
0.4 % of queue codes). The check is therefore against replay187, E-0187's torch reference of the same engine.
Harness mapping: the hook holds O and the queue per (layer, row); the HF cache holds the effective state O + sum P V^T; the read of step t
uses the exact pre-store S'_t (as v3); residual E_t = (O'_t + queue_t) - S'_t = the TOTAL per-write codec deviation of the effective state
(matrix encode + fp8 queue rounding) - differs from E-0185's E (matrix encode residual only) so that F reproduces EX by superposition
(FLOOR gate). At t_b: O = the exact state, queue EMPTY (exact pre-window history, as v3; the queue fills over the first 8 window writes).
Dither phase of the write of generated token n = n + 1 (the deployed count: prompt-end encode = 0). Codec weights w = 1 (no per-head plan exists
for these models; E-0185 used the Qwen3.5-4B HX1017 plan). Uniform width per model.
Models: the request names Nemotron-3-Nano-4B, Nemotron-Nano-9B-v2 and Qwen3.5-9B.
- qwen9: the codec transfers unchanged (K = V = 128, 32 heads < 64, 24 layers). RUN.
- nemotron (4B) and nemotron9: the codec does NOT transfer as is -> DESIGN NOTE ONLY, no run. What has to change:
  (1) 2-bit row-factor group: fit_codes groups the value axis in 32s; Mamba-2 P = 80 is not a multiple of 32 (reshape fails) -> a group of
      16, 40 or 80 must be chosen (a codec design decision, changes the 2-bit scale count);
  (2) dither key ((layer * 64 + head) * 128 + i) * 128 + j assumes heads < 64 and K, V <= 128: nemotron has 96 / 128 heads -> heads >= 64
      alias the next layer's heads (identical dither patterns) -> the key needs a head stride of H (kernel and reference both);
  (3) codec weights w [H, Kr]: no plan exists (w = 1, as qwen9; acceptable but stated);
  (4) scale axis / offset: the codec is symmetric (zero-centred levels, no offset) with r per read-axis row (N) and c per value column (P);
      Mamba-2 states carry a bias-like component (BASS; v3 nemotron needed 10-bit asymmetric RTN for the band) - a symmetric 2-4 bit grid may
      put every width far above the band; an offset (asymmetric) variant would be a NEW codec, not the deployed one;
  (5) PW queue: transfers structurally (Mamba-2 write = (dt x) B^T is rank-1 per head: key factor = B of the head's group (N), value dt x
      (P); A = a I, so key factors are only scaled by a and re-rounded) - an adapter in h186.mamba_step, no codec change.
  (1) and (2) are required for the codec to run at all; (4) decides whether a deployed-style width exists. Stop here for both nemotrons.
Protocol for qwen9 (as A, codec swapped): histories = Addendum A's qwen9 histories; calibration history 4, rows R0 / EX, W = 256, exact
pre-window history, uniform widths {2, 3, 4} (--codec hx); width by the same band rule and the same fallback ([0.0084, 0.0525], 'band edge');
none -> report, no pilot, no further width search. Pilot: histories 0-3, all rows, rank 8, frozen ana186 + seg186, verdict rules unchanged.
Scored separately from the RTN rows (own files; ana186 groups by (model, bits) and must not see RTN and hx rows together).
Order: Addendum A first (qwen9 histories needed); B's calibration after qwen9's histories exist (it does not wait for A's qwen9 result).
Predictions (mine): qwen9 hx width 3 bit; SUPPORTED with X/F in [0.5, 0.9] (lower than RTN: the fp8 queue and the dither add residual
the future-read subspace does not concentrate).

---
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

# E-0185 pre-registration v2.1 (after reviews v1 and v2; frozen before any E-0185 GPU output exists; code sha256 in results/prereg_code.sha256)
v2.1 = v2 (sha d908876f) amended by review v2 (equivalence rejection, common attainable energy gate, oracle-capture manipulation check,
forced-before-free run order); still no GPU output.
v1 (sha ad9c138c...7a85, results/prereg_v1.md) is superseded in full; no GPU output existed when v2 was written.

Question: under HX1017 + quad (Qwen3.5-4B, AWQ W4, KIVI K3 g128, PW-S8, subtractive quad dither on 2-bit heads; 6,997,856 B), is the
damage of a per-write state residual carried by the part that future reads see (read-visible), rather than by its size; can a write-time
(causal) estimate find that part; and why does exact state on all layers stop LESS often than exact state on J = {11,12,14} (E-0184)?

## Engine (br185 = E-0184 br184q, fixed quad decode; code/hook185.py)
Per step and head the kernel decodes O, reads o = (a S + k delta^T)^T q over S = O + 8 fp8 PW terms, then encodes
O' = a (I - beta k k^T) O + R0 v0^T. Residual of write t: E_t = dec(Q(O'_t)) - O'_t (O'_t from the kernel scratch X, CHK = 1; next-step
decode, 2-bit phase TT; bitwise == d170._dec_codes). First consumer: step t+1 through A_{t+1}; a read at s sees E_t^T g_{t,s},
g_{t,s} = A_{t+1} ... A_s q_s. Removal channel: S_arm = S_codec + D (fp32, outside the codec, no re-encoding change), D <- A_t D each step,
o_t += (A_t D_{t-1})^T q_t, D <- D - dE_t at window writes (exact superposition of the linear state map; T6).

## Prompts
Batch c (results/prompts_c; E-0182 generator, seed 1855): main panel P = math[:160] + struct[:40] (Phase A, Exp 1 thinking, Exp 2);
calibration C = math[160:180] + struct[40:48] (gates, Exp 0). Batch d (results/prompts_d; same generator, tag d seed 1856, struct only,
120 items, 0 text overlap with c; struct sha bba72a0e...777f): answer-window B2T reproduction. Seeds 185000 + item index (d: 185000 + 2000 + i),
common to every arm of an item.

## Gates (a failed gate stops the dependent experiment; smoke on 1 item before each full run)
- P (parity): 16 C rows, 512 tokens: graph vs eager, eager vs eager + hook with a null arm (G, D = 0) on every row. Required: eager ==
  eager+null-hook bitwise 16/16 (graph vs eager reported; Exp 1 arms and their R0 controls always run eager in the same job).
- G0 (mode-0 channel): 4 C rows, stopq all at t = 1; at t = 64 PERT adds eps N(0,1) rms (eps 0.05) to the f32 slab, DIN puts the same tensor
  into D. Required: mean KL(PERT || DIN) over steps 64-95 (up to the first token divergence) <= 0.05 x KL(PERT || EX), 4/4.
- G0q (real deployed engine, quad rows, PW queue on): at t = 64 DIRECT adds eps rms N(0,1) (eps 0.5) to the newest PW value vector v_7 on all
  layers (re-packed fp8; the applied change dv after packing); DCH puts p_7 dv^T into D with the codec untouched; BASE nothing.
  Required: mean KL(DIRECT || DCH) <= 0.05 x KL(DIRECT || BASE) over steps 64-95, 4/4 (64-71 also reported: before the entry rolls into O).

## Exp 0 (predictors vs the oracle; frozen criterion, no arm decision)
e0gen: 16 C prompts (12 math, 4 struct), deployed free rows from p0 to 1,536 tokens (graph). sens185: HF model (bf16 = the W4 AWQ weights
dequantised, FP state, torch chunk path) on each history: G_s = d/do_s sum_{t >= s} log p_t(y_t), y_t ~ p_t (T = 1, S = 2 draws), o = the
GDN core output (norm input) of every linear layer, stored for n >= 128. e0probe: probes forced along the same histories (eager), all 24
GDN layers / 768 heads. Runtime facts as in v1 (a_t, beta ||k||^2, expansion fraction, kappa, q-vs-r, capV_r / capR_r, V-energy fraction,
lag autocorrelation) are reported. Oracle slots: every 16th write per (history, layer), once the 64-query ring is full, E_t is propagated
over the next 64 reads of the same history: ORACLE = sum_s ||E_t^T g_{t,s}||^2; FISHER ORACLE = sum_s mean_S (G_s . E_t^T g_{t,s})^2 (slots with
full G coverage). Predictors known at write time: e2 = ||E_t||^2; omega = sum_k ||E_t[k,:]||^2 omega_hk with the static STEPQuant omega
(arXiv 2609.38169: E[g_k^2]; here E[r_k^2] pooled over the run); causal = (h_eff / 64) sum over the last 64 reads ||E_t^T r||^2, h_eff = sum_i abar^(2i);
ev8 = ||U_8 U_8^T E_t||^2 (U_8 = top-8 subspace of the last 64 queries; the Exp 1 V arm's direction).
Orderings: (A) across heads WITHIN WIDTH: per (history, slot time, bit width) Spearman over heads (all layers) of predictor vs target,
mean per history; (B) temporal within head: per (history, layer, head) Spearman over slots. Bootstrap over the 16 histories (paired).
FROZEN: CAUSAL_CAPTURES iff (A, oracle) rho(causal) - rho(e2) > 0 with CI excluding 0; CAUSAL_REPRODUCES_ORACLE iff (A, oracle) rho(causal) CI
lower bound >= 0.5. Also reported: rho(causal) - rho(omega), rho(ev8) - rho(e2), rho(omega) - rho(e2), the Fisher target, ordering (B), by width.
Use in Exp 1: if CAUSAL_CAPTURES fails, the free causal arms (V_end, O_end, V_256) are still run but any V null is read as "causal predictor
inadequate", never as rejection; the coordinator is told before Exp 1 starts.
Predictions (mine): A_t never expands; CAUSAL_CAPTURES yes (causal - e2 rho > 0.2); CAUSAL_REPRODUCES_ORACLE no (rho(causal) ~ 0.4-0.7:
reads beyond 64 steps and q drift); omega beats e2 but is below causal (static omega cannot follow the time-varying read direction);
ev8 between e2 and causal; the Fisher target ranks heads close to the oracle (rho(oracle, oraclew) high) but with layer-dependent scale.

## Exp 2 Phase A (2x2; also the source of the thinking-window histories)
P, free full-cap rows (16,384) from p0: QQ (deployed), JE (stopq@J at t = 1), OE (stopq@the other 21 layers), EE (stopq@all 24). Outcome
nostop. Reported: levels, EE - JE, rescues vs QQ, interaction (QQ - JE) - (OE - EE), discordant counts, by task.
Predictions: EE nostop > JE nostop in sign (E-0184 batch a +5.5 pp [1.0, 10.5]), CI may include 0 at n = 200; OE rescue < JE rescue.

## Answer window: B2T format-deficit reproduction (x4) + HX1017 headroom
x4h (plan HX1017): batch d R0 and EE (stopq all at t = 1) to the cap; x4b (plan B2T, /SSD/actquant_rloop/E-0183/plans/B2T.pt): R0 on batch d
+ batch c struct[:40] (HX R0 / EE of these from Phase A QQ / EE, same seeds). Format retained = a JSON object with all required keys after
the last </think>. Reported paired: deficit HX - B2T, headroom EE - HX, EE - B2T (all, d, c). B2T_DEFICIT_REPRODUCED iff HX - B2T > 0 with
CI excluding 0. Prediction: reproduced (E-0183 Zebra -61.7 was format loss), deficit >= 20 pp; HX headroom small (<= 5 pp).

## Exp 1 (CAUSE)
Histories. T (thinking): Phase A QQ rows (HX1017) with no </think> by 16,384, item order, first 40, t_b = 1024. A (answer): x4b B2T R0 rows
that emitted </think> at te and stopped; format-loss first, then retained, item order, up to 32; t_b = te + 1; all A rows run under B2T.
Removal (every arm, every write in its window, every quantised head of its scope): dE = orthogonal projection of E_t onto an ordered K-side
basis (whole directions, the last one on a random V-column prefix) with ||dE||^2 = (8/128) ||E_t||^2: FIXED rank 8, removed AND remaining
energy matched per write; a basis with less energy removes all it has (shortfall recorded; attainable energy min(target, basis energy) and
removed / target reported per arm). Bases: X ORACLE = top-8 eigenvectors of Omega_t = sum_{s=t+1..t+64} g g^T from the recorded future reads of
the same history (record pass = forced R0 along the history; forced rows only: diagnosis); Xw = bottom-8 (unread within the horizon);
V causal = top-8 subspace of the last 64 queries; O = random basis of V's complement; R = random basis of R^K; F = all of E (no matching).
On forced rows every removal arm except F uses a COMMON target per write and head: min(rho ||E_t||^2, energy each of the compared bases
X, Xw, V, O, R can remove from this residual), so compared arms remove the same energy (review v2); every forced arm also records the share
of the future-read energy it removed, read_frac = sum_s ||dE^T g_s||^2 / sum_s ||E^T g_s||^2 over the recorded 64 reads (manipulation check).
Free rows keep the plain rho target (no oracle at generation time; shortfall reported).
Forced rows (along the history, eager; window W_h = min(256, len - t_b - 65) writes, W_h >= 32 else no forced rows; mechanism read
dKL_X = mean over the window of KL(EX || R0) - KL(EX || X); EX = stopq@all at t_b): R0, EX, F_W, X_1, X_W, Xw_W, V_1, V_W, O_W, R_W,
{X, V, R}_g_W for G0 0-4, G1 5-9, G2 10-14, G3 15-19, G4 20-23.
Free rows (to the 16,384 cap; the verdict): R0, EX, F_end, V_end, O_end, R_end, V_256, R_256. Outcome y: T = stopped by the cap
(4,096-token exit y4k = local diagnostic only); A = format retained.
FROZEN DECISIONS per window (code/ana185.py exp1):
- G1 channel: median KL(EX || F_W) / KL(EX || R0) <= 0.25. F strength adequate: dKL(F_W) > 0 with CI excluding 0.
- energy gate: removed / residual energy of the compared arms (X vs R, X vs Xw; V vs R, V vs O) within 5 %, else the directional verdict
  is WITHHELD.
- mechanism (oracle): if G1 fails or F is not adequate: INADEQUATE, nothing read. SUPPORTED iff dKL(X_W) - dKL(R_W) > 0 and dKL(X_W) -
  dKL(Xw_W) > 0, both CIs excluding 0 (and the energy gate passes). REJECTED only by EQUIVALENCE: the 95 % CI of the paired ratio
  (dKL_X - dKL_R) / dKL_F (histories resampled jointly) lies inside +/- m, m = 0.5 (read_frac_X - read_frac_R) (half the effect the read-visible
  account predicts from the measured oracle capture); m < 0.05 -> UNINFORMATIVE. Otherwise UNRESOLVED. A failure to separate is never rejection.
- causal adequacy: V_W - R_W and V_W - O_W > 0 (CIs excl 0), dKL(V_W) >= 0.5 dKL(X_W), energy gate passes. Directional adequacy of the causal
  subspace is read from read_frac_V / read_frac_X (not from Exp 0's head ranking). A causal-only null = "predictor inadequate".
- RUN ORDER: forced rows (both windows) first. Free to-cap arms run only if the T-window oracle mechanism is SUPPORTED and the causal V is
  adequate; otherwise the coordinator is told before any free-arm GPU time (X wins / V fails -> improve the causal estimate; equivalence ->
  a live-vs-frozen requantization test comes before any read-based width rule). Boundary: D is never re-quantised, so the verdict concerns
  the transported residual; requantization-mediated damage stays open if X == R.
- sustained: X_W - X_1 and V_W - V_1 (CIs) reported.
- behaviour (free, at the cap; needs G2: EX rescue y(EX) - y(R0) > 0, CI excl 0): SUPPORTED iff y(V_end) - y(R_end) and y(V_end) - y(O_end)
  > 0 (CIs excl 0) and rescue(V_end) >= 0.5 rescue(F_end); CAUSAL NULL iff V_end - R_end CI includes 0 (read as predictor inadequate unless the
  oracle mechanism is REJECTED); else UNRESOLVED. Layer groups: X/V/R_g_W dKL and X - R, V - R per group reported, no decision.
Predictions (mine): G0, G0q, G1 pass; F adequate on both windows; oracle mechanism SUPPORTED (X >= 2x R, Xw ~ 0); causal V adequate on T
(V >= 0.5 X), possibly not on A (the answer's read direction changes at </think>); behaviour: G2 passes on T (EX rescue +10 to +25 pp) and A
(B2T deficit); V_end rescue > R_end on T; G2 (layers 10-14) has the largest group X dKL.

## Exp 2 Phase B (built ONLY if Phase A EE - JE nostop > 0 with CI excluding 0; else not run and reported as not reproduced)
Items: discordant (nostop(JE_A) != nostop(EE_A)) + up to 32 concordant, first divergence n* >= 2. From the same pre-divergence state
(EE[:n*] forced): 2x2 {precision EE = stopq all, JE = stopq J} x {token at n* = EE's, JE's}, then free to the cap; INJP / INJM (EE mode,
at n* outside-J state += +/-(state(SRC) - state(row)), SRC = JE mode forced along EE[:n*]). toward(.) = (.) x s, s = nostop(JE_A) - nostop(EE_A).
FROZEN READING (discordant): NOT REPRODUCED iff toward(JEtokJE - EEtokEE) is not > 0 (CI excl 0); else TOKEN (path change) iff mean token
effect toward > 0 (CI excl 0) and mean precision effect CI includes 0; STATE iff precision > 0 (CI excl 0) and token CI includes 0; TOKEN + STATE
iff both > 0; else UNRESOLVED; '+ signed outside-J contribution' iff STATE and INJP toward > 0 and INJP - INJM > 0 (CIs excl 0).
Prediction (mine): Phase A does not reach CI > 0 at n = 200 (then Phase B is not run); if it does: TOKEN (path change).

## Not run now
Exp 3 (solution) and the prospective equal-byte donor/recipient exchanges where our model disagrees with Eq. 8 / STEPQuant omega: only on the
coordinator's order. Candidate solution family logged: error feedback (residual carried to the next write; arXiv 2611.38968) if X/V is confirmed.

## Budget (16 GPU-h): gates + smokes 0.7; Exp 0 0.7; Phase A ~2.5; x4 ~1.5; Exp 1 ~8 (eager; rate from the smoke; if the projection exceeds
8 GPU-h the T and A panels are cut to the first 24 / 20 histories in selection order before any Exp 1 output is read); Phase B ~1.5 if built.

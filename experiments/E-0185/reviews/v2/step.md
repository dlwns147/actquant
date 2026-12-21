# E-0185 plan v2 (review v1 answered; prereg v2 frozen, sha d908876f; no GPU output yet)

What was taken from the ideas round i1 (decision / design / outside) and why:
- design + outside: STEPQuant (2609.38169) prices error through the read with a STATIC omega = E[g_i^2]; GGA Eq. 8 uses future-loss gradients. Taken as Exp 0 baselines: our causal write-time read estimate and the oracle future-read energy are compared against e2 and the static omega within width; the Fisher (VJP) oracle stands in for the gradient-weighted read.
- design: error feedback (2611.38968, 8-bit state lossless on Qwen3.5-4B with it) logged as the candidate solution family if the oracle read-visible mechanism is supported; no run now.
- outside: one-shot vs sustained restoration and the all<J anomaly (E-0184) kept as Exp 1 sustained arms and the Exp 2 2x2 replay; B2T format failures moved the answer window to a fresh B2T reproduction.
- decision angle (re-price widths under the served codec) set aside for now: it is Exp 3 / donor-recipient exchanges, only on the coordinator's order after Exp 1.

What each result changes: see the FROZEN rules below (Exp 0 CAUSAL_CAPTURES decides how a causal null is read; Exp 1 oracle X vs R is the only rejection route; x4 decides whether the answer window has an effect to explain; Phase B is built only if Phase A reproduces).

# E-0185 pre-registration v2 (after review v1; frozen before any E-0185 GPU output exists; code sha256 in results/prereg_code.sha256)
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
Forced rows (along the history, eager; window W_h = min(256, len - t_b - 65) writes, W_h >= 32 else no forced rows; mechanism read
dKL_X = mean over the window of KL(EX || R0) - KL(EX || X); EX = stopq@all at t_b): R0, EX, F_W, X_1, X_W, Xw_W, V_1, V_W, O_W, R_W,
{X, V, R}_g_W for G0 0-4, G1 5-9, G2 10-14, G3 15-19, G4 20-23.
Free rows (to the 16,384 cap; the verdict): R0, EX, F_end, V_end, O_end, R_end, V_256, R_256. Outcome y: T = stopped by the cap
(4,096-token exit y4k = local diagnostic only); A = format retained.
FROZEN DECISIONS per window (code/ana185.py exp1):
- G1 channel: median KL(EX || F_W) / KL(EX || R0) <= 0.25. F strength adequate: dKL(F_W) > 0 with CI excluding 0.
- mechanism (oracle): if G1 fails or F is not adequate: INADEQUATE, nothing read. SUPPORTED iff dKL(X_W) - dKL(R_W) > 0 and dKL(X_W) -
  dKL(Xw_W) > 0, both CIs excluding 0. REJECTED iff the X - R CI includes 0 AND |X - R| < dKL(F_W) / 3 (an oracle null at adequate strength is
  the ONLY rejection of the read-visible account). Else UNRESOLVED.
- causal adequacy: V_W - R_W and V_W - O_W > 0 (CIs excl 0) and dKL(V_W) >= 0.5 dKL(X_W). A causal-only null = "predictor inadequate".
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


## Ideas round i1 (blind authors' answers)

### decision
I've read the files and the opened papers; the answer is below.

# E-0185 · decision angle: pricing state widths under the codec that is actually served

## 1. Evidence

**Our records**
- The incumbent is the HX1017 widths with quad subtractive dither. It scores MATH 77.8 % vs 66.2 % and Zebra 85.9 % vs 78.2 % (tried.md:35, E-0173). HX1017 was picked by the empty-history exit-rate selector, whose prices come from the nearest-rounding codec (tried.md:34; `E-0169/results/probes/p5.md:31`). The widths were priced under one codec and are served under another. The user named exactly this as the missing step: "a width cost derived under subtractive dither" (user_words.md:144).
- Quad's gain comes almost entirely through fewer caps. Among finished MATH items the arms are level: DB7 97.4 % and quad 96.0 % (`E-0170/results/probes/fin.md:11`).
- State error explains 0.95 [0.78, 1.14] of the cap gap on MATH and 0.91 on Zebra (tried.md:7; `E-0176/results/probes/p1.md:16,22`).
- One width exchange perturbs every long generation (W = 1.000, tried.md:46). Batched exit probabilities differ by about 1e-5 (tried.md:32).
- irl1: for a fixed network, any read-based cost reduces to a weighted readout MSE (observability-Gramian family) (tried.md:24).
- lup1: the cross-write products of the nearest residual are already inside C_w, and 0.681 vs Eq. 8's 0.638 is unresolved (tried.md:17).

**Published**
- **GGA Eq. 8** ([2610.39931](https://arxiv.org/html/2610.39931)): C = (1/2N) Σ_t ‖G^wb_t ⊙ ΔS^(b)_t‖²_F. Here ΔS^(b) is the nearest-rounding residual of the candidate width on the unquantized trajectory. The adjoint carries future reads through J = q gᵀ + G^wb. The paper says the long or repetitive outputs are "not yet characterized".
- **STEPQuant** ([2609.38169](https://arxiv.org/html/2609.38169)): readout error is ŷ_t − y_t = E_{t−1}ᵀ A_tᵀ q_t (Prop. 1). Allocation minimises Σ_u L_u d_u(b), where d_u is reconstruction distortion (size) and L_u is lifetime from retention. The query does not enter the price.
- **SQuat** ([2503.24358](https://arxiv.org/html/2503.24358v2)): this is for KV, not state. It keeps the key residual orthogonal to a prompt-query subspace, at uniform 2-bit with no allocation. Its Theorem 1 bounds output error by |q(k − deq k)ᵀ|.
- **Subtractive dither:** it makes the total error statistically independent of the input. Non-subtractive dither only fixes moments ([Lipshitz 1992](https://hajim.rochester.edu/ece/sites/zduan/teaching/ece472/reading/Lipshitz_1992.pdf); Gray & Stockham 1993, IEEE TIT 39(3), record only, full text not opened).

## 2. Gap

Every published per-head state price puts a size statistic of the nearest-rounding residual into the cost: GGA's ΔS^(b) and STEP's d_u(b). Under subtractive dither the stored error no longer depends on the signal. Its per-element variance is set by the step Δ_u(b) and the dither law alone, and its cross-step correlation is set by the dither schedule, not by the state's movement.

The nearest residual is small wherever values sit near a level, for example the near-zero mass of heavy-tailed heads at 2 bits. Dither error stays at full variance there. So the cost ordering of two heads can flip when the codec changes from nearest to quad. No paper prices widths under subtractive dither, and the incumbent never did either.

The E-0185 question (does the read-visible component of the residual carry the damage, rather than its size?) is the same issue within one head.

**Gain ceiling:** about 3 pp MATH. FP32 state at K3 scores 80.97 % (`E-0176 p1.md:16`) against 77.8 % for the incumbent. The two item sets are not matched, so this is an estimate, not a measured paired bound. The cheapest verdict scorer has a paired 95 % half-width of about ±2.2 pp on MATH (fin.md:26). The ceiling is only about 1.4× the noise, so this matters for the model, but any accuracy win will be marginal. The Zebra ceiling is unknown from my files.

## 3. Hypothesis

**Mine (H-RV).** Under quad, the first-order damage that state error does to a head's readout is

  D_u(b) = σ²_d · Δ_u(b)² · Σ_k c_k · tr(R_u^(k)),

where:
- R_u^(k) = E_t[ Φ_{t+k,t}ᵀ q_{t+k} q_{t+k}ᵀ Φ_{t+k,t} ] is the read Gramian of future queries transported by A = (I − β k kᵀ)D (STEP Prop. 1);
- c_k is the lag autocorrelation of the quad dither sequence;
- σ²_d is its per-step variance.

D_u has no dependence on the signal and no cross terms with the state trajectory. GGA's functional form therefore becomes exact at first order under subtractive dither, but with the dither variance in place of the nearest residual. Damage to exit and answer format follows D_u, not ‖ΔS‖.

The weighting is gradient-free (read Gramian times output gain ‖W_o-column‖), which stays clear of the rejected "gradient as ours" (tried.md:10). If scales are per key row, the within-head version replaces Δ² tr R with Σ_r Δ_r² R_rr. In that version, the read-visible and size orderings differ by how anisotropic the queries are.

**Rival (chaos).** Once a long trajectory diverges, any perturbation of a given size does similar damage, whichever direction it points (E-0146, W = 1.000; memory note p74: "replay = chaos not bug").

**The 2×2 anomaly** (all-layer restore < restore of layers 11, 12, 14):
- H-RV is monotone at first order: restoring more layers can only remove read-visible error. It therefore predicts the anomaly is trajectory noise, so the order of the two restores should flip across seeds and items.
- A second rival is that dither in the other layers does useful work by breaking repetition. It predicts the order holds across seeds, and that putting iid noise of equal D_u back into the restored layers recovers the 3-layer result.

**Cheapest separating test (one GPU slice, teacher-forced, same batch):**
1. On fp generations, at positions where the fp model emits the exit or format token, inject at one HX1017 2-bit head an error of fixed Frobenius size.
2. Use two directions: (a) inside the top read subspace of R_u; (b) in its orthogonal complement.
3. Measure the change in exit-token log-probability against a same-batch baseline (tried.md:32 requires this). Use 20 heads and 64 positions.

**Kills H-RV:** damage from (b) is ≥ 0.5× damage from (a) at equal size, or the ranking of heads by D_u correlates with damage less well than the ranking by ‖ΔS_nearest‖ (paired bootstrap on the 20 heads).

The anomaly test is three seeds of the 2×2 plus an arm that restores all layers and re-injects iid noise.

## 4. Idea (conditional): pricing widths under the codec that is served

**Rule.** Keep the decision (one width per head from the menu at fixed bytes) and the exact per-head DP. Replace the price: use D_u(b) from §3 with Δ_u(b) taken from quad's own scale rule and c_k computed offline from the quad schedule. Compute R_u once, without gradients, by forward replay of the fp state transitions on the existing calibration traces (CPU or one GPU-hour).

**Where it decides differently.** It decides differently wherever ρ_u(b) = D_u(b) / (Eq.-8-form cost with ΔS_nearest) varies across heads. That happens for heavy-tailed heads, where ρ ≫ 1 and widening is under-priced by the nearest-based selector, and for heads with large dither lag correlation.

**No concrete case yet.** None of my files contain per-head residual or read-Gramian values, so I cannot show a head pair where the existing method picks x and this one picks y. Until the ρ_u table exists (CPU, existing snapshots, about 1 h), this is the same method by the prompt's rule. If no equal-byte pair of HX1017 heads has a ρ ratio above 2, retire it.

**Cost.** Run time: none, since only the widths change and the bytes are identical. Offline: one replay pass.

**Predicted scores.**
- Incumbent: 77.8 % MATH / 85.9 % Zebra (E-0173).
- This idea: unknown. Measure first the ρ_u spread and the number of width moves it induces relative to HX1017. The ceiling is about +3 pp MATH (§2).

**Retired by:**
- the §3 kill; or
- re-solved widths that tie HX1017+quad within ±2.2 pp on the E-0170 item set.

**Simplest control.** Re-solve with the same DP using size only (σ²Δ², no R_u). If that control gains as much, the gain comes from re-pricing for dither, not from read-visibility.

**Nearest published method by decision.** GGA Eq. 8 (per-head width from a weighted squared residual, [2610.39931](https://arxiv.org/html/2610.39931)). The difference: the residual statistic is the codec's signal-independent dither variance with its lag correlation, and the weight is a gradient-free transported query Gramian. STEPQuant ([2609.38169](https://arxiv.org/html/2609.38169)) prices size × retention lifetime with no queries.

**Relation to tried.md.**
- Not lup1 (G-0179): lup1 priced coherent cross-write products of nearest rounding. Under subtractive dither those cross terms vanish in expectation, which is the new assumption here.
- Not A2 (1220-0719): A2 switched the rounding mode per head; this keeps quad everywhere and changes only the widths.

Sources:
- [Low-Bit GDN Recurrent-State Quantization (GGA+PW), arXiv 2610.39931](https://arxiv.org/html/2610.39931)
- [STEPQuant, arXiv 2609.38169](https://arxiv.org/html/2609.38169)
- [SQuat, arXiv 2503.24358](https://arxiv.org/html/2503.24358v2)
- [Lipshitz et al. 1992, quantization and dither](https://hajim.rochester.edu/ece/sites/zduan/teaching/ece472/reading/Lipshitz_1992.pdf)


### design
## 1. Evidence

**Published**
- **STEPQuant** ([2609.38169](https://arxiv.org/html/2609.38169); Qwen3.8-27B, Kimi-Linear-48B) re-quantizes the whole state at every step (Eq. 4). It prices error through the read: Δy = Σ g_i E_i with g = Aᵀq, row weight ω_i = E[g_i²] (Eqs. 9–10), which is a static second moment. Width goes by lifetime L_u (Eqs. 7–8). Table 1: INT4 12.73 vs STEPQuant@4bit 80.51 (FP32 80.60). It names deferred materialization only as future work.
- **Weyl dither** ([2609.39185](https://arxiv.org/html/2609.39185); Mamba, Granite hybrids) rejects noise shaping because the stored residual "doubles the size of a state cache" (Sec. 7), leaving the rounding threshold as the only choice at equal storage. Lemma 2: per-write MSE is s²/12 for nearest and s²/6 for dither. Sec. 6.5 has a variant that quantizes only every 8th write.
- **DeltaLog** ([2608.15533](https://arxiv.org/html/2608.15533); GDN, KDA, RWKV6) is a speed method with an FP32 base. One GDN step is a lazy scalar decay plus one rank-1 term k_t·u_tᵀ with u_t = β_t(v_t − S_{t−1}ᵀk_t), so the erase shares the key factor. Logical state: Eq. 7. Merge every M = 8 (Table 3). Kernel 1.34–1.60× on H200 (Sec. 5.2). No quantized base, no accuracy claim.
- **Joint KV + state** ([2611.38968](https://arxiv.org/abs/2611.38968); Qwen3.5 0.8–9B): its abstract ties the cited results to error feedback (8-bit state without it: GSM8K 0.600 → 0.345; Qwen3.5-4B is lossless at 8-bit with it). I read only the abstract.

**Ours**
- Quad "transforms and re-encodes the old matrix every decode step, retaining eight pure writes" (`process/ideas/1220-0719-G_80-S2/B.md:6`), i.e. 512 encodes per head per 512 writes (`B.md:7`).
- The 8-slot queue is already paid for: 2 × (786,432 + 24,576) B of 6,998,272 (`E-0170/results/probes/p1.md:24`).
- Damage is made by ongoing writes. On Weq, Past = −8.3 [−22.9, +4.2] and Future = +41.7 [+20.8, +64.6] (`E-0184/results/d1/finding_donor.md:19`).
- Stopping quantization at the first answer token restores Zebra parsing from 27.1 % to 100 % (`E-0184/results/exp3/finding.md:9,15`).
- Corrected exit rescue on 24 capped histories: all layers +25.0 [8.3, 41.7], layers 11,12,14 +27.1 [12.5, 41.7], W+ +33.3 (`finding_d1.md:28–31`).
- Replay state-error size did not predict accuracy (`tried.md:33`, E-0175).
- Quad costs about 60 integer operations per element per token and runs at 2,768 tok/s against 3,648 for nearest rounding (`p1.md:26`).

## 2. Gap

Every published and tried method chooses the **width per head** (STEP, GGA, PACE, HX1017, DB7, C5-DP) or the **per-element rounding threshold** (nearest, SR, Weyl, quad). All of them keep one design fixed: dense re-encoding of the whole matrix at every token.

Our records say the damage is the stream of fresh write residuals, not the stored error. STEP's ω_i cannot express this: it is a time-averaged weight, while the delta rule itself shrinks the error along a just-written key by (1 − β_t), and the per-token re-encode then re-injects white residual in that same direction.

**Open question:** is the exit and format damage set by how often white residual is re-injected into directions that upcoming queries read, or by the per-read residual size, which only width changes? No paper combines a quantized base with deferred materialization, and the one nearby remedy we recorded (B1, `tried.md:52`) was not run.

**Gain:**
- Upper bound on the panel: +25.0 pp exit rescue from stopping quantization, and W+ exceeds it at +33.3.
- Scorer noise on the same panel: CI half-width about ±15 pp (n = 24, K = 2).
- On the goal measure the gain is unknown. The nearest anchors are HX1017+quad at MATH 77.8 / Zebra 85.9 (`tried.md:35`) and state error explaining 0.95 / 0.91 of the cap gap (`tried.md:7`).

**"All-layer restore < layers 11,12,14":** the difference is 2.1 pp against intervals of ±15, and Exp 3 shows the opposite order (97.9 vs 62.5, `finding.md:8`). It is not an established fact. Compute the paired RJ − Rall interval on the existing rows (0 GPU-h) before explaining it.

## 3. Hypothesis

**H (read-visible re-injection).** Behavioural damage scales with the residual component along recently written keys, which later queries read and which the delta rule had just corrected. That component is renewed at full size s²/6 by every dense re-encode.

**Rival (size).** Damage follows the per-read residual magnitude, so only width matters and re-encode frequency and direction are irrelevant.

**Cheapest test.** The E-0184 D1 panel and stopq harness (br184q, p1, 24 capped + 16 finished histories, K = 2; about 1,030 s per job), with interventions on layers 11,12,14 only. Tile is 128 × 128, K_8 = span of the last 8 keys:
- **V:** quad as now, then restore the exact residual component along K_8. Size falls by at most 8/128 = 6 %; the visible part is removed.
- **Z:** restore everything except the component along K_8. Size falls by at least 94 %; the visible part is kept.
- **M8:** re-encode only every 8th step, exact in between.

| | V rescue | Z rescue | M8 |
|---|---|---|---|
| H predicts | ≥ 1/3 of RJ (≥ 9 pp, CI excluding 0) | null | ≈ V |
| Rival predicts | null | ≈ RJ | null |

**H is killed** if V is null while Z rescues. The token/error swap 2×2 in the question is not needed for this.

## 4. Idea: quantized-base delta log (block-merged state)

**Wrong decision.** At every token quad re-rounds all 16,384 elements of a head to absorb a change that is exactly one scalar and one rank-1 term.

**Design.** Same codes, widths (HX1017), quad dither and bytes.
1. **Decay:** multiply the head's existing stored scale factor in place. No element is re-rounded and no field is added.
2. **Queue:** the 8 slots hold (k_t, u_t) with u_t = β_t(v_t − S̃_{t−1}ᵀk_t), instead of pure writes (k_t, v_t). Same slots and format.
3. **Read:** o_t = gain · decode(S̄)ᵀq_t + Σ_i (k_i·q_t)·u_i. A base decode and matvec already happen each step for the erase.
4. **Merge:** every 8th step fold the log into the base and encode once with quad. The dither phase counts merges.

**Worked case.** A 2-bit head in layer 12 over the 512-write replay (`B.md:7`). Per-encode dither variance is s²/6 (Weyl paper, Lemma 2); erase is ignored in the arithmetic below.

| | Quad | Delta log |
|---|---|---|
| Dense encodes | 512 | 64 |
| Error along a key written since the last merge | renewed at s²/6 every step | shrinks by (1 − β) per write of that key, stored exactly in u |
| Accumulated variance, retention a = 0.99 | (s²/6)/(1 − a²) = 50.3 units | (s²/6)/(1 − a¹⁶) = 6.7 units |
| Accumulated variance, a = 0.5 | 1.33 units | 1.00 units |

**Cost.**
- Persistent bytes: zero added, provided the two assumptions below hold.
- Encode operations: about 33 → about 4 per element per token. Decode is unchanged.
- tok/s: unknown; measure with `kbench170.py`. DeltaLog's 1.34–1.60× is for an FP32 base.
- Build: about 3 engineering days by analogy with B1's estimate.
- Scoring: about 7 GPU-h (E-0170 projection, `p1.md:30`).

**Assumptions to measure first, on replay:**
- u_t survives FP8 slots. DeltaLog keeps it in FP32 to avoid cancellation (Sec. 3.4).
- The stored scale factor is a float that decay can multiply into.

**Prediction.** Unknown for both arms on the goal measure; the incumbent is 77.8 / 85.9. Run test M8 first. Its rescue on the panel is the forecast, with a ceiling near +25 to +33 pp exit.

**Retire if** M8 and V are null, or MATH/Zebra accuracy at equal bytes has a paired upper bound below +2 pp over HX1017+quad.

**Control.** If the gain is really from write retention rather than fewer re-injections, the same block-flush queue with a per-token base re-encode will give the same gain. Block merging keeps a write exact for 1–8 steps (mean 4.5), against a rolling 8 now.

**Nearest published method by decision.** DeltaLog decides when to materialize, for speed, on an FP32 base. Here the same deferral decides when rounding error enters a low-bit base, and the delta rule's erase acts as error feedback that needs no stored residual, which the Weyl paper (Sec. 7) says noise shaping would require.

**Against `tried.md` B1 (not run).** B1 halved encodes and cut the queue to 6 slots. This folds the erase into the value factor, so there are 8× fewer encodes with all 8 slots kept.


### outside
## Evidence

**Closed quantity.** The per-head bit-width vector under a fixed state-memory budget. The open decision is which information about a write must survive for the model to behave correctly. Keep HX1017+quad fixed while identifying that information (`question.md:3–4`, `user_words.md:97,144`).

Huang et al. explicitly recognize that equal-magnitude residuals differ through their direction, subsequent queries and downstream mappings. GGA uses future-loss gradients, while PW preserves recent writes separately. On Qwen3.5-4B/9B, GGA+PW-S8 achieved seven-task averages of 69.83%/78.63%. [GGA, introduction and abstract](https://arxiv.org/html/2610.39931v1)

Yao et al. incorporate memory lifetime and key-row readout impact into STEPQuant, reporting near-FP32 accuracy at nominal six bits on Qwen3.8-27B and Kimi-Linear-48B-A3B-Instruct. [STEPQuant, abstract](https://arxiv.org/abs/2609.38169)

Our evidence separates three phenomena.

- **Repeated writes.** On DB7/K3, sustained state restoration reduced nontermination by 62 percentage points at p1. A one-shot restoration changed it by +4 [−12,+21] pp (`experiments/E-0184/results.jsonl:2`).
- **Nonmonotonic restoration.** After the implementation fix, on 200 nonbenchmark HX1017+quad prompts, nontermination was 65% unmodified, 59% with all layers restored, and 53.5% restoring only J={11,12,14}. The all-minus-J difference was +5.5 [1.0,10.5] pp. DB7 had the opposite ordering (`experiments/E-0184/results/d1/finding_d1nb.md:10,20–21`).
- **Format.** On 32 selected B2T ZebraLogic format failures, stopping quantization at answer onset recovered 72.9 [62.5,82.3] pp of format retention. Restoring J recovered 42.7 pp. These are different widths from HX1017 (`experiments/E-0184/results.jsonl:12`).

## Gap

**Can a write error invisible to subsequent exact recurrent reads become behaviorally damaging through the next quantization operation?**

A read-visible versus orthogonal intervention alone cannot distinguish direct readout from an error that changes future rounding boundaries. The latter would make an apparently invisible direction important and undermine a width model based solely on query visibility. Both published accounts above leave this intervention unresolved.

The corrected 5.5 pp reversal measures an exit discrepancy, with approximately 2.4 pp standard error inferred from its interval. Its recoverable accuracy gain is unknown. HX1017+quad achieved 77.80% MATH and 85.90% ZebraLogic, giving absolute accuracy ceilings of 22.20 and 14.10 pp. The historical paired nearest-versus-quad scorer had SE 1.18 and 1.12 pp respectively (`experiments/E-0173/results/probes/p4.md:21–25`). Neither ceiling measures the share addressable by this mechanism.

## Hypothesis

**Cause.** Import the finite-horizon unobservable subspace from control theory. Dahleh, Dahleh and Verghese establish that the nullspace of the stacked observation operator contains precisely the initial perturbations invisible over that horizon ([Discrete-Time Analysis, §24.3, equation 24.3 and following discussion](https://eng.libretexts.org/Bookshelves/Industrial_and_Systems_Engineering/Book%3A_Dynamic_Systems_and_Control_%28Dahleh_Dahleh_and_Verghese%29/24%3A_Observability/24.03%3A_Discrete-Time_Analysis)).

For one head, write the fixed-input recurrence in key-by-value orientation as \(S_i=A_iS_{i-1}+B_i\), with read \(q_i^\top S_i\). Stack rows \(q_i^\top A_i\cdots A_{t+1}\) for the next two reads into \(O\). For realized write residual \(E\), define

\[
V=O^\dagger OE,\qquad N=E-V.
\]

**Proposition.** With identical inputs, unchanged PW contributions and exact subsequent transitions, injecting \(N\) after write \(t\) leaves both reads unchanged. With requantization, this guarantee disappears.

**Proof sketch.** Exact read differences stack to \(ON=0\). At the next write, let \(D(X)=Q(X)-X\). The additional state difference is \(D(X+A_{t+1}N)-D(X)\). This difference need not lie in the remaining observation kernel. Even coordinatewise rounding can map a cancelling pair of perturbations into unequal code changes.

I hypothesize that this conversion of invisible error into visible error contributes materially to repeated-write damage. The strongest rival is direct read visibility followed by token divergence, with requantization contributing little additional causal effect. The restoration reversal could then arise entirely from different generated histories.

## Cheapest discriminating measurement

Use fresh nonbenchmark prompts, the deployed br184q codec and identical dither counters. Preserve the PW queue. The earlier approximate emulator failed deployment parity by 25–27.1 pp (`experiments/E-0184/results.jsonl:6`).

1. At a common prefix, record one historical-state write and the following two transitions. Construct \(V,N\) using the actual future transitions. Scale each to the smaller nonzero Frobenius norm. Report degenerate cases separately.
2. Cross injected component \(V/N\) with the next historical-state write being either live quad or **frozen residual**. Frozen residual applies the unperturbed branch’s recorded additive quantization error to the perturbed prequantized state. Include zero-injection controls in both branches. This keeps the baseline trajectory identical.
3. Replay the two tokens identically. Verify the frozen-\(N\) read difference against numerical precision. Measure second-read change, changed codes, and paired exit/format logit changes. Repeat with opposite injection signs to expose directional asymmetry.
4. For the all-versus-J reversal, cross the first divergent token from each branch with the two pre-token recurrent states, holding KV and sampler draws common. Continue freely to 16,384 tokens. Report the paired nontermination contrast within each imposed token and the token-by-state interaction. Measure answer parsing separately.

**Kill condition.** Retire requantization-mediated invisibility if live-\(N\) produces no resolved excess behavioral effect over frozen-\(N\) while matched \(V\) does, or if the restoration ordering follows the imposed token alone. A null result with insufficient precision remains unresolved.

This changes the information needed by a subsequent width model. The earlier observability derivation reduced to weighted readout MSE (`tried.md:24`). Here the intervention isolates the nonlinear writeback path that its fixed-transition proof excludes.

**No allocation remedy yet.** No recorded head-level case establishes this conversion or an equal-byte width decision it would reverse. Measure that first. The diagnostic adds no serving operations or stored bytes. Its GPU cost and prospective accuracy gain remain unknown.

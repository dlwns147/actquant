# E-0185 pre-registration (frozen before any E-0185 GPU output exists; code sha256 in results/prereg_code.sha256)

Question: under HX1017 + quad (Qwen3.5-4B, AWQ W4, KIVI K3 g128, PW-S8, subtractive quad dither on 2-bit heads; 6,997,856 B), is the
behavioural damage of the per-write state residual carried by the part of the residual that future queries read (read-visible), rather
than by its size; and why does exact state on all layers stop LESS often than exact state on J = {11,12,14} on fresh prompts (E-0184 D1-nb)?

## Engine (br185 = E-0184 br184q, fixed quad decode; code/hook185.py)
Per step and head the kernel decodes O, reads o = (a S + k delta^T)^T q over S = O + 8 fp8 PW terms, then encodes
O' = a (I - beta k k^T) O + R0 v0^T. Residual of write t: E_t = dec(Q(O'_t)) - O'_t, with O'_t read from the kernel's scratch X
(CHK = 1 on the S-plan launch) and the decode of the next step (2-bit: phase TT; unit-tested bitwise against d170._dec_codes).
First consumer (source-verified, T4): step t+1 through A_{t+1}: delta o_{t+1} = E_t^T r_{t+1}, r_{t+1} = a (I - beta k k^T) q_{t+1}.
Removal channel: S_arm = S_codec + D, D <- A_t D each step, o_t += (A_t D_{t-1})^T q_t, D <- D - dE_t at window writes (exact
superposition of the linear state map; T6: F-to-end == exact-from-t0 to 3e-8 on a toy codec; dinit == perturbed state).

## Prompts
Batch c (code/mkprompts185.py = E-0182 generator, tag c, seed 1855): 180 DeepScaleR math + 48 JSON-struct, 0 overlap with batches a/b
(src_row and text). Main panel P = math[:160] + struct[:40] (Exp 1 + 2); calibration C = math[160:180] + struct[40:48] (Exp 0 only).
math.json sha256 d972842f...916f, struct.json fa780290...3002. Seeds 185000 + item index, common to all arms of an item.

## Gates (smoke, before the experiments; a failed gate stops the dependent experiment)
- P (parity): 16 C rows, 512 tokens: graph vs eager plain path, and eager vs eager with the hook installed and a null arm on every row
  (CHK = 1, D = 0). Required: eager == eager+null-hook bitwise 16/16 (graph vs eager reported; if not bitwise, every Exp 1 arm and its
  R0 control run eager in the same job anyway).
- G0 (channel on the real engine): mode-0 rows; at t = 64 PERT adds eps N(0,1) rms (eps 0.05, all layers) to the f32 slab, DIN puts the
  same tensor into D. Required: mean KL(PERT || DIN) over steps 64-95 (before any token divergence) <= 0.05 x KL(PERT || EX) on 4/4 rows.
- Smoke on 1 item per probe before each experiment's full run.

## Exp 0 (runtime facts; no decision except the rank rule)
16 C prompts (12 math, 4 struct), deployed free rows from p0 to 1,536 tokens, probes on all 24 GDN layers / 768 heads. Reported per head,
per bit width and per layer: quantiles of a_t and beta_t ||k_t||^2; fraction of steps where A_t = a_t (I - beta k k^T) expands
(a max(1, |1 - beta ||k||^2|) > 1); ||E_t||^2; alignment kappa = sum ||E_t^T r_{t+1}||^2 / sum (||E_t||^2 ||r_{t+1}||^2 / K);
sum ||E_t^T q_{t+1}||^2 / sum ||E_t^T r_{t+1}||^2 (wrong-consumer check); causal capture capV_r = 1 - sum ||E_t^T (I - U_r U_r^T) r_{t+1}||^2 /
sum ||E_t^T r_{t+1}||^2 (U_r from queries up to t, window 64) vs the same with a random rank-r subspace (capR_r), r in {4, 8, 16, 32};
energy fraction ||U_r U_r^T E_t||^2 / ||E_t||^2; signed lag autocorrelation rho(l) of x_t = E_t^T r_{t+1}, l = 1..32, and its sum.
FROZEN RANK RULE: r = smallest of {4, 8, 16, 32} with pooled (all quantised heads, energy weighted) capV_r >= 0.5; none -> 32.
Predictions (mine): A_t never expands (fraction 0: a <= 1, beta in (0, 1), ||k|| = 1); kappa in [1, 4] for 2-bit heads; q-vs-r ratio in
[0.9, 1.3]; capV_8 in [0.4, 0.8] with capR_8 ~ 8/128; rank rule picks 8 or 16; V-energy fraction at r = 8 in [0.05, 0.2]; lag sum of rho
for 2-bit heads <= 0 (quad residuals anti-correlated, as E-0182 measured on the state).

## Exp 2 Phase A (2x2; also the source of Exp 1's histories)
P, free full-cap rows (16,384) from p0: QQ (deployed), JE (stopq@J at t = 1), OE (stopq@the other 21 layers), EE (stopq@all 24).
Outcome nostop. Reported: levels, EE - JE, rescues vs QQ, interaction (QQ - JE) - (OE - EE), discordant counts; by task.
Predictions: the anomaly replicates in sign (EE nostop > JE nostop; E-0184 batch a +5.5 pp [1.0, 10.5]) but its CI may include 0 at n = 200;
OE rescue < JE rescue; negative interaction (the two exact regions are not additive).

## Exp 1 (CAUSE)
Histories: Phase A QQ rows. T (thinking window): no </think> by 16,384, item order, first 40, branch t_b = 1024, free rows to t_b + 4,096,
outcome y = </think> emitted within the 4,096 tokens (exit). A (answer window): </think> at te and stopped; format-loss rows first
(struct: no JSON object with all required keys after the last </think>; math: no \boxed after it), then retained, item order, up to 32;
t_b = te + 1, free rows to t_b + 2,048, outcome y = format retained. Forced rows (both windows, along the QQ history, 320 tokens):
mechanism read dKL_X = mean over the 256 window steps of KL(EX || R0) - KL(EX || X).
Arms (same seed per history): R0; EX = stopq@all at t_b (positive control); F_all_{256, end}; {V, O, R}_all_{1, 256, end};
{V, O, R}_g_{1, 256} for G0 0-4, G1 5-9, G2 10-14, G3 15-19, G4 20-23 (all 24 layers covered). All quantised heads of the scope.
V: dE = U U^T E (rank from the rule, window 64 queries up to t); O: alpha (I - U U^T) E; R: alpha W W^T E (W uniform random rank r per
write); alpha sets ||dE||_F^2 = ||U U^T E||_F^2 per row, head and write (equal energy); F: dE = E. 'end' = every write to the end of the row.
Added to the plan's one-write / 256-window arms: the 'end' arms, because E-0184 found behaviour moved only by sustained-to-the-end changes
(one-shot null both ways); the forced KL window has 256 writes, where end == 256, so forced rows carry no end arms.
Gates: G1 channel validity: median over histories of KL(EX || F_all_256) / KL(EX || R0) <= 0.25 (F removes the codec residual of O; the
PW fp8 terms stay). G2 positive control: EX rescue (y(EX) - y(R0)) CI excludes 0 -> behavioural reading informative.
FROZEN DECISIONS per window (code/ana185.py exp1):
- mechanism (if G1): SUPPORTED iff dKL(V_all_256) - dKL(R_all_256) and dKL(V_all_256) - dKL(O_all_256) both > 0 with CIs excluding 0
  AND dKL(V_all_256) >= 0.5 dKL(F_all_256); REJECTED iff the V - R CI includes 0 and |V - R| < dKL(F_all_256) / 3; else UNRESOLVED.
- behaviour (if G1 and G2): the same rule on rescue y(X) - y(R0) with the *_all_end arms (V >= 0.5 F_all_end).
  "V == R" (REJECTED) rejects the read-visible account.
- sustained > one write: dKL(V_all_256) - dKL(V_all_1) CI excluding 0 (and behaviour V_all_256 - V_all_1 reported).
- layer groups: V_g_256 dKL and rescue per group reported with V - R; no decision.
Predictions (mine): G1 passes; G2 passes on T (EX rescue +10 to +25 pp) and possibly not on A; mechanism SUPPORTED on both windows
(V recovers >= 50 % of F's dKL, O and R <= 25 %); behaviour SUPPORTED on T if G2 passes; dKL(V_256) > dKL(V_1); among groups G2 (10-14)
has the largest V dKL. My uncertainty: persistent slow-decay heads keep E_t for hundreds of steps, read by queries outside the 64-query
subspace, so V may carry clearly less than half of F (then UNRESOLVED, not REJECTED, unless V == R).

## Exp 2 Phase B (only items with a first divergence n* >= 2 between JE and EE)
Items: every discordant item (nostop(JE_A) != nostop(EE_A)) + up to 32 concordant ones (controls). Rows per item (same seed): SRC (JE
mode, forced along EE[:n*], source only); BASE (EE mode, forced to n*, then free); JEREP (JE mode, forced to n*, then free); SWAP (EE mode,
token n* forced to JE's, then free); INJP / INJM (EE mode; at n* the outside-J layers' exact state += +/-(state(SRC) - state(BASE row))
i.e. JE's signed outside-J error put into / sign-flipped into the exact row once, exact after). Outcome nostop at 16,384.
Score: toward_X = (y(X) - y(BASE)) * s with s = nostop(JE_A) - nostop(EE_A) from Phase A (unbiased under a null manipulation; a sign
from the Phase B replay would be biased, shown on synthetic data); JEREP's toward = the effect to explain in this job.
FROZEN READING (discordant items): path change iff SWAP toward > 0 (CI excl 0) and >= 1/3 of JEREP's, while INJP - INJM CI includes 0;
signed contribution iff INJP toward > 0 (CI excl 0) and INJP - INJM > 0 (CI excl 0); multi-write interaction iff SWAP, INJP and INJM
toward all have CIs including 0 while JEREP toward > 0 (CI excl 0); otherwise unresolved; if JEREP toward is not > 0 (CI excl 0) the
anomaly does not reproduce in the replay and nothing is read. Concordant items: every toward ~ 0 expected (s = 0 there; levels reported).
Prediction (mine): path change (SWAP carries the effect; one-shot +/- injection does nothing, like E-0184's one-shot nulls).

## Budget (16 GPU-h): gates + smokes 0.5; Exp 0 0.5; Phase A ~2; Exp 1 ~6-8 (eager; rate measured in the smoke; if the projection exceeds
8 GPU-h the T and A panels are cut to the first 24 / 20 histories, in item order, before any Exp 1 output is read); Phase B ~1.5.
Not run without the coordinator: Exp 3.

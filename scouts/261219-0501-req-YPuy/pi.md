# PI draft (blind; written 12-19 05:1x before codex.md was opened; user G-91)

Weaknesses of the gradient for this problem (theory | our record)
| weakness | theory | our record |
|---|---|---|
| valid only for small errors | first-order Taylor; Eq. 8 reads the slope at the fp state | state error per layer is 0.26-1.26 of the state at 7 MB (E-0142); consistent, not a proof that it causes misorders |
| adds units measured alone | damage saturates and interacts | whole plan = 0.14-0.68 of the sum (E-0128 p24b) |
| prices one fresh rounding of the fp state | the codec re-rounds its own error and takes its scale from it | exact replay 130-270x smaller (E-0139); one layer 3,824x in norm (E-0142) |
| depends on the text and horizon of the trajectory | adjoint of a long or unstable trajectory | 16K traces: -18.75 points (E-0138); cause open |
| looks at given tokens, not its own | open loop | shared by every distance score; not special to the gradient |
Against a simple "replace it": covariance + bias terms did not predict better (E-0075); measured distance costs lose to the gradient by 5.7 and 9.2 points (p27, p52); a direction score lost by 14 (E-0050).

Fields considered: cooperative game theory (Aumann-Shapley path price), nonlinear dynamics (finite-size Lyapunov exponent, chao-dyn/9606014: equals the usual exponent only for small errors), goal-oriented error estimation (dual-weighted residual: the adjoint again, plus a remainder), reliability (FORM: needs a failure surface = benchmark events, dropped), large deviations (same, dropped), global sensitivity (Sobol: thousands of whole-plan runs, dropped).

## PI-1
```gaps
gaps:
- title: "Price state precision by how finite rounding errors grow in the deployed recursion, not by the slope at zero error (finite-size Lyapunov analysis)"
  root_question: "Is the cost of a low-precision recurrent memory set by its sensitivity to small errors or by whether the codec's own finite errors keep growing once they exist?"
  contribution: "If finite growth decides, precision belongs to heads whose re-rounded error grows at the given width, and gradient-based state allocators choose the wrong heads at low bit widths; they would be replaced by a forward, gradient-free table."
  source_type: "bridge (our observation x a paper's account)"
  source: "Aurell et al. chao-dyn/9606014 (growth of finite errors; read as search excerpt only); E-0142 p1 (one layer 3,824x norm); E-0139 (independent-injection prices 130-270x too large)"
  thesis: "D1 math model of the state quantization cost (G-80, G-90, G-91)"
  hypothesis: "For head h at width b run the exact PW recursion S~_t = Q_b(a_t(I - b_t k_t k_t^T) S~_(t-1) + aged write) on the captured fp inputs, with scales taken from S~. Let u = normalized readout and D_(h,b)(t) = 1 - cos(u~_t, u_t), which ignores error parallel to the state. Cost C(h,b) = sum_t w_h(t) D_(h,b)(t), w_h(t) = energy share of head h's gated output in its layer's residual update (forward only). Growth rate lambda_(h,b)(delta) = <ln(2)> / <T(delta -> 2 delta)>; lambda -> the ordinary exponent as delta -> 0 (contracting here, since the erase and decay shrink), so any lambda > 0 is an effect of finite error and scale feedback that Eq. 8 cannot see. Assumptions: head-local inputs (errors of other heads ignored); w taken at fp. Prediction: some heads have lambda > 0 at 2 bit and < 0 at 3 bit; equal-byte exchanges that lift them to 3 bit and pay with non-growing heads are ordered against Eq. 8."
  rival: "Eq. 8 DP; the unweighted live readout error (0.482 on the 21 plans) and C_w (0.681): if the post-norm angle with live growth orders exchanges like C_w, nothing is new. Outcome possible under it and excluded by a win: the DP plan differs from C_w's and Eq. 8's on < 5 % of state bytes."
  estimand: "Share of state bytes on which the DP plan of C differs from Eq. 8's and C_w's, and the sign of the first-order exchanges that flip"
  poc: "Math: show when the head-local map contracts for small error and has a finite-size growing branch (width, decay, write size); it must be sharper than the norm bounds that certified nothing (stb1) and the energy split whose numbers were missing (csx1). Check: 4 captured 16K traces, 768 x 5 cells simulated offline, projected < 1 GPU-h, timed first"
  win_kill: "WIN: growth branch exists on real inputs, the plan differs on >= 5 % of bytes from both, forecast frozen -> contest. KILL: no width-dependent growth, or the same plan -> retired"
  secondary: "whether the 3,824x layer is reproduced head-locally; whether growth explains the loss of the 16K-trace Eq. 8"
  arithmetic: "about 2e13 FLOP for 252 M head-steps (estimate from the qphJ K1 packet), no network run beyond 4 captures"
```

## PI-2
```gaps
gaps:
- title: "Path-averaged (Aumann-Shapley) price of state precision: the whole plan's finite damage split exactly over heads"
  root_question: "Do gradient allocators fail at low bit because each unit is priced alone at full precision, so saturation and interaction are missed?"
  contribution: "If yes, a price measured in the context of the deployed plan chooses better widths at the same bytes; state allocators should be iterated on the plan instead of read from the fp model."
  source_type: "bridge"
  source: "SaturQ, arXiv:2607.12266 (v1 title 'Saturation Makes Quantization Error Additive'): damage g(sum b_i) with g = c(1 - e^-u), attribution phi_i = integral of <grad F(t), delta_i>; 11-23 % lower KL than a gradient allocator on Qwen3-30B-A3B (abstract via search; the author's Model Optimizer post read); weights only, no state, no generated accuracy. Ours: E-0128 p24b (0.14-0.68 of the sum)"
  thesis: "D1 math model of the state quantization cost"
  hypothesis: "phi_(h)(P) = (1/K) sum_k sum_t <grad_(o_h,t) F(path point k), o~_h,t(P) - o_h,t>, with o~ from the plan's real PW run; sum_h phi_h = the plan's finite divergence exactly as K grows (completeness). Break rates b_(h,w) solve phi_h = c a_h integral prod_(j != h)(1 - t a_j) dt; then an additive DP on b, repriced at the new plan until it stops changing. Small error: returns to a first-order price (not to Eq. 8's squared one)."
  rival: "The method itself is SaturQ's: ours only if state accumulation adds a term it lacks; otherwise it is a baseline. Its order of whole plans cannot beat the divergence it splits (replay: 0.715, not shown better than 0.638), and measured-divergence allocations already lost to Eq. 8."
  estimand: "Whether the context price reorders the H7 / HG7 / HX1017 exchanges against Eq. 8"
  poc: "Proof plan: completeness on the PW path; condition for order independence (state layers in series through K3 attention may break it). Check on stored 24-trace replays first"
  win_kill: "WIN: reorders the shared misorders with a frozen sign and beats Eq. 8 DP at 7 MB; KILL: same plan, or order independence fails"
  secondary: "c and break rates per layer"
  arithmetic: "K = 2 backward passes per plan and text batch, a few GPU-h; strided probes only"
```
```searches
searches:
- {query: "Aumann-Shapley path integrated gradient attribution mixed-precision quantization bit allocation", where: "web", hits: ["arXiv:2607.12266 SaturQ: Saturation-Aware Mixed-Precision Quantization"], open: "weights only; no recurrent state, no generation accuracy"}
- {query: "finite-size Lyapunov exponent quantization recurrent network", where: "web", hits: ["arXiv:2006.14123 On Lyapunov Exponents for RNNs"], open: "infinitesimal exponents only; no quantization cost found"}
refs:
- {id: "arXiv:2607.12266", title: "SaturQ: Saturation-Aware Mixed-Precision Quantization", url: "https://arxiv.org/abs/2607.12266", checked: "2026-12-19"}
papers:
- {id: "arXiv:2607.12266", title: "SaturQ: Saturation-Aware Mixed-Precision Quantization", date: "2026-07", result: "11-23 % lower KL to BF16 than ModelOpt AutoQuantize (gradient) on Qwen3-30B-A3B at 4.2-6.0 effective bits", assumption: "damage = monotone function of a sum of unit costs (order independence)", endpoint: "calibration KL, single forward passes", open: "recurrent state, KV cache, accumulation over generation, benchmark accuracy", contradicts: "isolate-and-sum sensitivities (HAWQ-V2 style)"}
```

# PI draft (blind; written 12-18 23:3x before codex.md existed; user G-90)

Fields considered (PI): 
| field | imported law | mapping | fact it would explain | kept? |
|---|---|---|---|---|
| communications + associative-memory capacity | information lost to added noise on top of existing interference, log-det, saturating | read = recalled value + crosstalk + rounding noise | additive squared cost orders wide range but not the low-bit end | kept (1) |
| epidemiology / input-output economics | next-generation matrix, final size (I-K)^-1 s | layers infect layers with error | middle layers 10-17 matter most; KV precision changes early layers' cost | kept (2) |
| finance (portfolio) | risk = x' Sigma x, correlated assets | signed head errors add before projection | cross-head terms | no: same form as CLADO (2307.05657) / CoopQ pairwise quadratic programs and as C_w |
| nonlinear dynamics (synchronization, bubbling) | transverse Lyapunov exponent, intermittent bursts | quantized copy driven by same tokens | repeat spread of C_w | no: csx1 / stb1 / stc1 already cover growth; no separate price |
| survival analysis / first passage | hazard of absorption | finishing = absorption | cap-hit gap | no: needs finishing events, so benchmark-tied; vsp1 already there |
| toxicology (mixtures) | Bliss / Loewe synergy | low-bit heads as doses | interaction | no: descriptive, fitted, no mechanism |
| control (observability, Gramian) | reachable-observable energy | write/read directions | weights | no: 2609.30950 does it |
| numerical analysis | backward error, probabilistic rounding bounds | rounding in a recurrence | 130-270x smaller replay | no: STEPQuant / lht1 cover it |

## PI-1
```gaps
gaps:
- title: "State precision as lost recall information: rounding noise judged against the interference the associative memory already has (communications / memory-capacity theory)"
  root_question: "Is the damage from a low-precision recurrent memory set by the energy of the rounding error, or by how much recalled information it removes given the crosstalk the memory already carries?"
  contribution: "If information loss wins, precision belongs where recall is clean and informative, and heads already dominated by their own interference (or already destroyed) should give up their bits; every published state allocator sums unsaturated squared errors and would do otherwise."
  source_type: "bridge (our observation x a paper's account)"
  source: "Fast-weight / linear-attention capacity: arXiv:2102.11174 (more associations than key dimensions -> retrieval error), arXiv:2505.19488 (retrieval signal-to-noise ratio), arXiv:2605.05189 (capacity thresholds); log-loss remote source coding (information bottleneck as CEO problem). Ours: E-0153 p4 (Eq. 8 0.90 broad, 0.638 at 7 MB; worst-head 0.507). Found by abstract / search summary only; passages not read in full."
  thesis: "D1 math model of the state quantization cost (G-80, G-90)"
  hypothesis: "Per layer, the gated projected recurrent output at token t is y = m + x + n(P): m = part recalled from the writes whose keys match the query, x = crosstalk from the other writes, n = signed error of plan P summed over heads. On generic text with the full-precision state estimate Sigma_m, Sigma_x; from the codec applied to the same trajectory estimate Sigma_n(P), cross-head covariances included. Cost L(P) = sum_layers 1/2 [logdet(I + Sigma_x^-1 Sigma_m) - logdet(I + (Sigma_x + Sigma_n(P))^-1 Sigma_m)]: the Gaussian recall information lost. Small noise: L -> 1/2 tr(G Sigma_n), G = Sigma_x^-1 - (Sigma_x + Sigma_m)^-1, a forward-only weighted error. Large noise: L is capped by the layer's whole recall information, so it is concave in the error of an already broken head. Assumptions: second-order (Gaussian) statistics; the recall / crosstalk split is identifiable from the read coefficients q_t' Phi_{t,i} beta_i k_i; errors measured on the reference trajectory. Prediction: among equal-byte 7 MB plans, where Eq. 8 charges a 2-3 bit head far more than its recall information, L ranks the plan that concentrates damage in few interference-dominated heads above the plan that spreads it; on broad plans it agrees with Eq. 8."
  rival: "GGA Eq. 8 with the same DP; the observability-Gramian weight (arXiv:2609.30950), which is an unsaturated readout MSE without an interference floor. Outcome possible under them and excluded by a win: the saturating and the linearized (1/2 tr G Sigma_n) versions rank the plans equally, i.e. only the weight matters."
  estimand: "Spearman of the frozen L with measured accuracy differences on the 210 common-cell 7 MB pairs, minus Eq. 8's 0.638"
  poc: "deliverable: math. Proof plan: (1) derive L and its two limits, (2) show when the plan order under L differs from any additive table, (3) equal-byte exchange rule. Assumption checks before scoring: share of head-width cells with Sigma_n not small against Sigma_x; stability of the m / x split to the match threshold; one reference capture of 4 x 16K generic tokens, offline codec replay per head and width, no live plan runs; under 2 GPU-h."
  win_kill: "WIN: L >= 0.91 and above its own linearized version -> new equal-byte plans on fresh items. KILL: L and the linearized form agree within noise, or L <= 0.64 -> saturation is not what Eq. 8 lacks."
  secondary: "which heads are interference-dominated; overlap with the long-memory heads"
  arithmetic: "detectable gain +0.27 on 21 plans (E-0153 p4); ceiling 0.956 held out; capture + replay under 2 GPU-h"
```

## PI-2
```gaps
gaps:
- title: "Error as an epidemic between layers: next-generation matrix of state-error transmission and its final size as the plan cost (epidemiology / input-output analysis)"
  root_question: "Is a precision plan's damage the sum of what each part injects, or the size of an outbreak decided by how strongly parts reinfect each other through the network and the next token?"
  contribution: "If transmission decides, the right plan protects the parts that pass errors on, not those with the largest own error, and there is a sharp byte level where damage jumps; additive tables and layer-local state models cannot show either."
  source_type: "bridge (our observation x a paper's account)"
  source: "Next-generation matrix / final-size theory (Diekmann, Heesterbeek, Metz 1990; from memory, not re-read); p73 (layers 10-17 at equal bytes +17.9 +- 2.2); state cost of layers 0-11 shrinks to 0.15-0.30 under K3 KV; a cliff near 7 MB. Nearest in our area: arXiv:2504.09629 (layer-to-layer quantization error propagation, weights), CLADO arXiv:2307.05657 (pairwise cross-layer terms)."
  thesis: "D1 math model of the state quantization cost (G-80, G-90)"
  hypothesis: "Let e_l be the error energy in layer l's recurrent state per generation interval (its memory length). e = s(P) + K(P) e, K_lj(P) = error energy arriving in layer l's state per unit error energy leaving layer j (through keys, values, gates of later layers), with K_ll the part that layer l's own re-rounding adds. Cost = w' (I - K(P))^-1 s(P); R(P) = spectral radius of K. Below 1 the outbreak is finite and superadditive in the injections; near 1 the cost diverges until nonlinear saturation. K is measured once from layerwise perturbations on generic text, s from the codec; no gradients, no benchmark data. Assumptions: transmission linear in energy at the error sizes of 7 MB plans; signed cancellation between layers negligible; K separable into a reference part and a width factor. Prediction: the combined error of two low-bit layers exceeds the sum of their single errors most when the first feeds the second (early -> middle), and the cost favours protecting layers with a large column sum of (I - K)^-1 rather than large own error."
  rival: "Additive Eq. 8 (its adjoint already includes later layers' sensitivity, so it has the (I - K0)^-1 w part but with K fixed at the reference and no width-dependent reinfection). Outcome excluded by a win: single-layer damages add up on the pair runs."
  estimand: "excess of two-layer over summed single-layer damage, then Spearman on the 210 pairs"
  poc: "deliverable: math. Proof plan: final-size formula, monotonicity, when it changes an equal-byte exchange against a fixed adjoint. Assumption check: 24 single-layer perturbation replays and 12 pairs at network stride 16 on generic text, about 5 GPU-h; the repeat spread seen in E-0154 (up to 2x) is the main precision risk."
  win_kill: "WIN: superadditivity above repeat noise and the cost ranks >= 0.91. KILL: pairs additive within noise -> K's width dependence is irrelevant and the fixed adjoint is enough."
  secondary: "R(P) of the 21 plans against the byte level of the accuracy cliff"
  arithmetic: "36 runs x 4 streams x about 2 min = about 5 GPU-h; repeat SD about 0.3-0.5 of the mean, so only excess above about 50 % is visible with 4 streams"
```

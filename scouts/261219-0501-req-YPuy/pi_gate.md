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

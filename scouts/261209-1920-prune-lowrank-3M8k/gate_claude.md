I reviewed one candidate, K1, and recommend **REJECT** (class: incremental).

**Which internal records it builds on**
- **C-0154 and E-0070:** whether a layer-0 state error lives on through the attention KV rows it writes. E-0070 is still running, so this premise isn't settled yet.
- **C-0156 and E-0073:** pricing components by the stopping decision instead of whole-sequence gradients. E-0073, its feasibility check, has not run yet.
- **E-0069 (2B, 64 docs):** swapping only the KV rows written during the perturbation removes 0.66 [0.57, 0.76] of the later NLL tail, and transplanting them carries 0.56 [0.45, 0.64]. But the tail itself is only +0.0153 nats (lower 95% bound +0.008). It appears only at layer 0; layers 1–2 and 20 leave no tail.
- **Graveyard:** G-0165 (update-direction score for state-bit allocation) and G-0169 (state writeback) are the nearest dead state-allocation ideas. Neither one's revive condition is met or touched by K1.

**Nearest published work**
- **Plane (arXiv:2612.02307, §3 "Calibration"):** picks the basis as the top 13 eigenvectors of the uncentered second moment of the recurrent readout, pooled per head over each 3-layer recurrent group. It adds a per-request rank-8 residual. It compares no other selection rule: no gradient, Fisher or KV-aware selection.
- Plane already names K1's premise as a limitation: "A direction can carry substantial state energy and contribute little under those queries."
- Plane does not compress attention KV or count it in memory, and it tests RULER, LongBench and needle tasks, not reasoning.
- **Searches:** I found no published Fisher- or gradient-weighted basis selection for GDN or Mamba states. The closest is 2602.04852, which reduces the state by joint selection of components. But loss-aware low-rank selection is a standard move in weight and KV compression (FWSVD, ReCalKV).

**Case against**
1. **The rival covers K1 by construction.** Full future-loss gradient selection already includes the KV pathway, and K1's own rival section says so. Plane's readout vectors are the very signal that later becomes the KV rows. Keeping only the KV slice of the gradient is a narrower objective, and the candidate gives no reason why dropping the direct recurrent path should help. At best it is a calibration-objective knob. If it wins, the likely reason is sampling noise, not a mechanism.
2. **The internal evidence points the wrong way on size.** The KV-carried effect is 0.015 nats and shows up only at layer 0. Plane shares one basis per 3-layer group, so at most one group could choose a different basis. The design can only resolve about ±5.5 points (256 problems). A tiny NLL tail confined to one group is very unlikely to move answer accuracy that much. So the likely result is an interval spanning zero, which the candidate's own rule calls "unresolved."
3. **The selector is weak.** One of the three selectors ranks a handful of bases by correct/incorrect outcomes on 64 dev problems. That is noisy selection by dev accuracy, not a principled calibration rule.
4. **The premise is unproven.** It depends on C-0154, whose test (E-0070) hasn't reported. No record shows that Plane loses reasoning accuracy on Qwen3.5-4B at all.
5. **It overlaps open work.** The "price by the completed-answer decision" part is C-0156 applied to basis selection, while the KV-persistence part is C-0154. Neither is meant as a codec allocation rule. The C-0156 thread should have its feasibility result first.

**If it wins / if it loses:** A win would be a calibration tweak to one recurrent-state codec, so reviewers would call it incremental. A loss teaches nothing beyond what E-0070 will already say.

```gate
gate:
- {id: "K1", verdict: REJECT, class: incremental, pattern: "wording-only; knob", parent: "C-0154 (hypothesized; E-0070 running) x C-0156 (hypothesized; E-0073 feasibility not run)", missing: "", searched: "2026-12-09; 'gradient-aware OR Fisher-weighted low-rank recurrent state compression Gated DeltaNet Mamba basis selection 2026'; 'hybrid linear attention state compression downstream attention KV aware calibration low-rank state'; read arXiv:2612.02307 v1 HTML §3-§5 (first 100k chars); grep claims/outcomes/graveyard for C-0154, C-0156, E-0069, E-0070, basis, low-rank", nearest: "arXiv:2612.02307 §3 Calibration: basis = leading c=13 eigenvectors of uncentered readout second moment pooled per head over 3-layer groups; limitation 'A direction can carry substantial state energy and contribute little under those queries'; no gradient/KV-aware ablation; attention caches uncompressed, no reasoning tasks. Internal: E-0069 done (KV-row swap removes 0.66 [0.57,0.76] of a +0.0153-nat layer-0 tail; layers 1-2, 20 no tail); C-0154 hypothesized, E-0070 running; C-0156 hypothesized; G-0165/G-0169 dead state-allocation ideas, revive conditions not touched", shown: "Plane picks the basis by readout energy and names the energy-vs-use mismatch itself; E-0069 shows the KV-carried part of a layer-0 state error is real but ~0.015 nats and confined to layer 0; loss-aware low-rank selection is standard in weight/KV compression", open: "whether a KV-write-restricted objective beats the unrestricted future-loss gradient at equal rank: no mechanism predicts the restricted objective wins, and the expected effect (one 3-layer basis group, a 0.015-nat tail) is far below the 5.5-pt half-width", reason: "The rival (full future-loss gradient) contains the KV pathway by construction, so restricting the target is an objective knob with no prediction beyond the rival. Internal evidence puts the KV-carried effect at ~0.015 nats, layer 0 only, so at most one Plane sharing group could change basis; a 5.5-pt-resolving test will almost surely span zero ('unresolved' by its own rule). One selector ranks bases on 64 binary dev problems (noisy dev-accuracy selection). The premise depends on C-0154 (E-0070 running) and on unshown Plane reasoning headroom on Qwen3.5-4B. The decision-endpoint part duplicates C-0156.", contribution: "A KV-write-weighted choice of the shared value basis for one GDN state codec improves completed-answer accuracy at equal peak memory: a calibration-objective tweak to Plane, incremental at a main venue."}
```

```searches
searches:
- {query: "gradient-aware OR Fisher-weighted low-rank recurrent state compression Gated DeltaNet Mamba basis selection 2026", where: "web search", found: ["arXiv:2602.04852", "arXiv:2611.06084", "arXiv:2608.17896"], conclusion: "No published gradient/Fisher-weighted basis selection for GDN/Mamba state; 2602.04852 reduces state by joint component selection (criterion not confirmed as gradient-based).", date: "2026-12-09", by: "claude-gate"}
- {query: "hybrid linear attention state compression downstream attention KV aware calibration low-rank state", where: "web search", found: ["arXiv:2505.24357", "arXiv:2608.30386", "arXiv:2611.08133", "arXiv:2611.38968"], conclusion: "No KV-aware state-basis calibration in hybrids; low-rank calibrated compression exists for KV (ReCalKV), state checkpoint compression (DASC) leaves KV untouched.", date: "2026-12-09", by: "claude-gate"}
- {query: "arXiv 2612.02307 method section (basis selection, ablations)", where: "arXiv HTML v1, §3-§5", found: ["arXiv:2612.02307"], conclusion: "Basis = top-13 eigenvectors of readout second moment per head pooled over 3-layer groups; no gradient/KV-aware ablation; RULER/LongBench/NIAH only; attention caches uncompressed and uncounted.", date: "2026-12-09", by: "claude-gate"}
refs:
- {id: "arXiv:2602.04852", title: "The Key to State Reduction in Linear Attention: A Rank-based Perspective", url: "https://arxiv.org/abs/2602.04852"}
- {id: "arXiv:2611.06084", title: "Shallow Encoding Emits Deep Memories", url: "https://arxiv.org/abs/2611.06084"}
- {id: "arXiv:2608.17896", title: "Dynamic Compression in Recurrent Networks", url: "https://arxiv.org/abs/2608.17896"}
- {id: "arXiv:2505.24357", title: "ReCalKV: Low-Rank KV Cache Compression via Head Reordering and Offline Calibration", url: "https://arxiv.org/abs/2505.24357"}
- {id: "arXiv:2608.30386", title: "DASC: Decay-Aware State Compression for Hybrid Linear-Attention Serving", url: "https://arxiv.org/abs/2608.30386"}
- {id: "arXiv:2611.08133", title: "Beyond K/V Caches: Cross-Model State Handoff in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/abs/2611.08133"}
papers:
- {id: "arXiv:2612.02307", read: "§3 Calibration / Prompt processing / Spectral & Plane updates; §4, §4.2, §5.1 (first 100k of 108k chars)"}
```

Sources:
- [arXiv:2612.02307 (Plane)](https://arxiv.org/html/2612.02307v1)
- [arXiv:2602.04852](https://arxiv.org/html/2602.04852v1)
- [arXiv:2611.06084](https://arxiv.org/pdf/2611.06084)
- [arXiv:2608.17896](https://arxiv.org/pdf/2608.17896)
- [ReCalKV, arXiv:2505.24357](https://arxiv.org/pdf/2505.24357)
- [DASC, arXiv:2608.30386](https://arxiv.org/pdf/2608.30386)
- [arXiv:2611.08133](https://arxiv.org/pdf/2611.08133)
- [arXiv:2611.38968](https://arxiv.org/pdf/2611.38968)

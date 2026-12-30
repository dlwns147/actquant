# Codex: GO
```text
VERDICT: GO
Whether switching damage estimates halfway through the required byte savings improves naturally completed correct answers over existing whole-plan search is unresolved. Size unknown. Measure that difference first.

Closest published work

November 2026 — https://arxiv.org/html/2611.38968v1
§2, Joint KV-Cache and Recurrent-State Quantization: “We therefore use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.” Same joint budget. §4.5 evaluates width pairs directly.

September 2025 — https://arxiv.org/html/2509.12019v1
AMQ §3.4: “we introduce a surrogate quality predictor that estimates model performance using a small set of JSD-labeled samples.” This already learns damage from whole-plan prediction changes. It searches weight configurations iteratively. Appendix G reports 65.59 versus greedy 62.57 average accuracy at three bits.

September 2026 — https://arxiv.org/html/2609.25916v1
CASA §4.2: “we accept the candidate with the largest loss reduction”. It starts with a complete weight allocation, then directly evaluates promising swaps using next-token loss.

October 2026 — https://arxiv.org/html/2610.39931v1
GGA §4.2.3: “Both stages are solved by global dynamic programming”. Gradient-weighted recurrent-state costs determine both allocations. Appendix B fixes the resulting tables.

May 2025, revised July 2026 — https://arxiv.org/html/2505.18610v2
PM-KVQ §3.1: “gradually decreasing them in the order of 16, 8, 4, and 2 bits.” §3.2 minimizes additive KV sensitivities by integer programming.

On-file matches

arXiv:2611.38968 | part | Joint budget, uniform widths.
arXiv:2509.12019 | part | Whole-plan divergence predictor, evolutionary search.
arXiv:2609.25916 | part | Two-stage allocation, direct swap evaluation.
arXiv:2610.39931 | part | State sensitivity and reallocation.
arXiv:2505.18610v2 | part | Progressive KV cuts.
arXiv:2505.18610 | part | Same PM-KVQ work.
arXiv:2605.18475 | part | Learns weight preferences through reconstruction.
OpenReview:Ha1JYBbjAn | part | Measures KV interactions. Listing only, PDF blocked.

Remaining IDs assessed from local listings only.

arXiv:2502.04420 | part | Searches complete KV configurations.
arXiv:2607.23047 | part | Samples upstream weight plans.
arXiv:2608.30564 | part | Local candidates selected by global loss.
arXiv:2410.14649 | part | Staged evaluation of budget-preserving swaps.
arXiv:2610.25431 | part | Searches cache allocations across layers.
arXiv:2509.08315 | part | Evolutionary cache allocation.
arXiv:2610.18642 | part | Additive KV damage estimates.
arXiv:2605.06675 | part | Separable KV distortion.
arXiv:2605.08317 | part | Joint eviction and precision allocation.
arXiv:2609.24298 | part | Bit and rank allocation using divergence.
arXiv:2612.21564 | part | Complete residual-codec choices evaluated by divergence.
arXiv:2609.38169 | part | Propagated state damage estimates.
arXiv:2608.27513 | part | Decay-based state allocation.
arXiv:2609.30950 | part | Readout-weighted state allocation.
arXiv:2609.07966 | part | Learns cache choice under constraints.
arXiv:2609.37988 | part | Trains adaptive cache precision and depth.
arXiv:2611.23388 | part | Whole-model divergence guides recipe search.
arXiv:2611.28318 | part | Equal-byte genetic selection.
arXiv:1811.08886 | part | Learns hardware-constrained bit choices.
arXiv:2607.00908 | part | Task-conditioned additive allocation.
arXiv:2611.35589 | part | Fisher-based allocation.
arXiv:2609.33923 | part | Data-free sensitivity ranking.
arXiv:2609.01587 | part | Compares global and local weight restoration.
OpenReview:34VlQmtqkM | part | Predicts plan accuracy from isolated effects.
arXiv:2506.08018 | part | Gradient-ranked KV layers.
arXiv:2608.23599 | part | Distortion-based KV allocation.
arXiv:2612.22714 | part | Query-calibrated KV allocation.
arXiv:2610.06479 | part | Predicts output divergence for eviction.
arXiv:2611.10096 | part | Coordinates KV precision across agents.
arXiv:2612.14202 | different | Executes mixed KV policies.
arXiv:2402.02750 | different | Supplies the cache codec.
arXiv:2611.40077 | different | Changes recurrent forgetting.

Need and comparison

Hybrid serving faces a real decision. Joint quantization §6 reports that 8-bit state adds just 0.004 nats yet drops GSM8K from 60% to 34.5%. Prediction fidelity alone can mislead.

Compare against AMQ adapted to both memories, CASA-style direct swaps, and the joint grid. Match calibration evaluations and actual peak bytes. Test switching at 0%, 50% and 100% on fresh items. No opened paper establishes the halfway threshold theoretically.

Settings that matter

Weights — PM-KVQ and joint study use BF16. W4 effect unknown.
Items — Joint §5 samples 200 GSM8K problems without completion filtering. 48.5% hit 4096 tokens.
Sampling inherited — Joint §5 matches 1/20/.95, one seed. Engine settings unverified.
Window and codec — PM-KVQ §4 uses first and latest 128 tokens, group 128. Separate effect unknown.
State — GGA Table 1 retains 32 FP16 pivots. PW-S8 gains 18.92 points on 4B. Inherited clip .5 and lambda .05 unverified.
Joint grid — §6.6 feedback raises KV4/state6 from 10% to 55.5%, costing another 16 state bits.
Forgetting — https://arxiv.org/html/2611.40077v1 reports κ=2 gains 12.5 points on 4B MATH-Dev at 16K.
Other cap, codec and grading differences have unknown isolated effects.
```

# Claude: GO
I've finished reading the folder and checking the closest papers; here is the answer.

```
VERDICT: GO — The general idea is already published: ranking precision cuts by
estimates learned from whole-plan measurements, instead of adding up per-cut
damage. What nobody has measured is how much that gains when one memory cap is
shared between the recurrent state and the attention cache of a hybrid model.
Size unknown, so measuring it is the first step. The nearest evidence of size
comes from CNNs and ViTs (CLADO): +6 to +12 top-1 points under tight budgets,
about 0 under loose ones.

Closest works
- CLADO, https://arxiv.org/abs/2307.05657 (2023-07). Read in full.
  Quote: "ignoring cross-layer dependencies consistently and significantly
  degrades MPQ performance" (Table 1: diagonal-only CLADO* vs CLADO, e.g.
  ViT 54.42 → 66.60). Shares: interaction terms measured from joint cuts,
  beyond the per-cut estimates. Differs: weights only, a full quadratic
  solver, no switch between estimators partway through.
- AMQ, https://arxiv.org/abs/2509.12019 (2025-09). Read in full.
  §3.4 fits an RBF predictor to "the Jensen–Shannon divergence ... between the
  logits of the quantized model and that of the original". Table 12: greedy
  per-layer ranking 62.57 vs predictor 65.59 average accuracy (Llama-2-7B,
  3 bit). Shares: damage learned from whole plans. Differs: weights only,
  no KV or state.
- CoopQ/SPQE (the search snippet called it IMPQ), https://arxiv.org/abs/2509.15455
  (2025-09). Read in full. Shapley values over groups of layers, then a
  quadratic program with the interaction terms. Table 1: 20–80 % lower
  perplexity than LLM-MQ sensitivity; the margin grows as the budget tightens.
  Weights only.
- 2611.38968 (2026-11). Read in full. §2: "We therefore use uniform group
  quantization within each memory"; §4.5 chooses the configuration by a grid
  search over measured loss. Shares: the shared state/KV budget. Differs: no
  per-head allocation.
- GGA+PW, 2610.39931 (2026-10). Abstract only. State heads only, allocated by
  a per-head gradient cost (the folder's note says the cost is diagonal).
- EvoPress, 2410.14649. Seen in a listing only: argues summed layer scores are
  not monotone in whole-model error and scores whole plans by KL.

Is the need real? Yes. Anyone serving a hybrid model under a memory cap today
uses PM-KVQ for the KV cache, GGA+PW for the state, or a uniform grid
(2611.38968). No one learns how cuts in the two memories interact. The
half-savings switch point has no theory behind it in any of these papers.

Strongest method to compare against: a fully learned whole-plan predictor
(AMQ/CoopQ style) applied to the state+KV menu, alongside fully additive
GGA cost + PM-KVQ. The plan must beat both, not just the additive one.

Settings
- Exact window: PM-KVQ also keeps the first token exact; Kitty
  (2511.18643, listing) recovers +8.28 avg by keeping 32 sink tokens in
  FP16. Ours keeps K tokens 0–127, which is closer to sink-keeping.
  Effect on ranking unknown.
- State error feedback: 2611.38968 shows it matters (6-bit GSM8K .105 → .560).
  Left out here, with a stated reason.
- Cap by ledger: KV Pareto (2512.01953, listing) shows prefill chunking moves
  peak memory by 23 % at 128K. A ledger cap can rank plans differently from
  measured peak.
- PM-KVQ widths: the paper uses 16>8>4>2, here 4>3>2 (from the user).
- Items: 2510.08730 (listing) says about 250 items are needed to separate pairs
  under 3.5 pp; 200 items × 2 seeds is borderline.
- Inherited and still OPEN: sampling taken from br185; clip .5 and lambda .05.
- Others (AWQ W4, Hadamard+KIVI with random signs, FP8 PW queue in all arms,
  forgetting, metric): no published value contradicts them.

Opened: CLADO, AMQ, CoopQ, 2611.38968, 2604.13440 (HTML).
Abstract only: GGA+PW, MixQuant, MultiAlloc. PDFs of AMQ and 2604.13440 would
not render; their HTML versions were used.
```

IDs from the files:
- 2610.39931 GGA+PW: part (cost is per head and additive, not learned from plans)
- 2611.38968: part (uniform widths; grid search)
- 2505.18610 PM-KVQ: part (KV only, whole layers)
- 2607.23047 MixQuant: part (averages over sampled upstream plans; weights)
- 2610.18642 MultiAlloc: part (KV only; additive)
- OpenReview:34VlQmtqkM composable margins: part (composes per-block effects into whole-plan accuracy; weights, MMLU)
- 2607.00908 TASA: different (additive ILP)
- 2611.35589 Fisher knapsack: different (block-diagonal cost)
- 2609.33923: different (random-probe sensitivity, weights)
- 2609.34866: part (greedy with joint terms; weights)
- 2605.18475 GAMMA: different (reusable preferences, weights)
- 2509.08315 EvolKV, 2610.25431 MOSAIC: part (whole-plan search; eviction budgets, not precision)
- 2602.22268 AutoQRA: different (fine-tuning)
- 2609.07966 MetaKV: part (learned whole-configuration predictor; one setting picked per prompt)
- 2603.08727 ARKV: different (per-token actions)
- 2612.21564 LoopDelta: part (KL-chosen allocation inside one codec)
- NeurIPS2026-LCFM-173810: part (learned per-layer state allocation collapses to protecting the first layers; a warning for the plan)
- 2609.01587: different (weights; global finer groups)

Sources:
- [CLADO](https://arxiv.org/html/2307.05657v2)
- [AMQ](https://arxiv.org/html/2509.12019)
- [CoopQ/SPQE](https://arxiv.org/html/2509.15455v2)
- [2611.38968](https://arxiv.org/html/2611.38968)
- [KL Lens 2604.13440](https://arxiv.org/html/2604.13440)
- [GGA+PW](https://arxiv.org/abs/2610.39931)
- [MixQuant](https://arxiv.org/abs/2607.23047)
- [MultiAlloc](https://arxiv.org/abs/2610.18642)
- [EvoPress](https://arxiv.org/abs/2410.14649)


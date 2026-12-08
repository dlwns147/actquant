# Theses — the project's directions (process/theses.md; PI; at most 4 active)

A thesis is the field-level question a paper would answer, not a topic. Every adopted claim names the thesis it moves
(PROCESS.md step 1); a claim that moves none is not adopted. Opening, retiring or replacing a thesis is a
decisions.jsonl row for the user (it does not block work on the other theses). Retired theses move to the bottom.
T-1..T-3 opened 12-07 by the PI from CHARTER §1 and the engine threads T13 / T15-T19; the user confirms (Q-001).

## T-1 · What a search metric must measure to reflect each benchmark (benchmark-free dropped 12-09) · active, Transformer priority (user 12-09, CHARTER §2a: score first, search method built on it) · opened 2026-12-07
- Question: mixed-precision LLM compression (weights + KV cache + KV pruning) is selected by fidelity to the FP16 model (KL / JSD / hidden-state error on calibration text); why does an allocation with WORSE fidelity win the downstream decisions, and what quantity predicts it?
- Competing accounts: (a) fidelity is right but noisy (better estimation fixes it); (b) decisions depend on error reaching specific decision tokens / answer identity (copy suffixes, class labels, abstention), which average fidelity on prose does not weight; (c) some errors help (compression corrects FP16 errors).
- Strongest prior result: KL / JSD-guided mixed-precision search (HAWQ / sensitivity-based, AMQ / EvoPress style) and "Accuracy is not all you need" (arXiv:2407.09141: flips cancel in aggregate accuracy); none explains a fidelity-ranking reversal at matched memory.
- Contribution if resolved: a metric derived from how error reaches scored decisions that selects allocations beating knapsack and grid at matched memory; compression-search papers would stop using prose fidelity as the objective.
- Evidence so far: ~100 fidelity readings fail (CHARTER §6); E-0019 (knapsack higher error, wins); E-0011, E-0012, E-0032 (decision-subspace, shuffle agreement, passage order: not supported).
- Retire when: a frozen metric wins the prospective trial (CHARTER §7), or three theory-derived metrics with distinct mechanisms fail it.

## T-2 · Why a structured per-layer allocation beats search at equal memory · active · opened 2026-12-07
- Question: an MCKP knapsack on per-layer sensitivities beats uniform allocations by 14-27 points and ties the best grid, while a 200-round surrogate search improves no budget in 162 of 200 batches; what property of the joint W / KV / pruning space makes good allocations rare and how should a search method find them without the knapsack's configs?
- Competing accounts: (a) good allocations are a thin structured set (precision profiles that uniform sampling never reaches, E-0030) that a search reaches only with the right move set; (b) the search's proposal step is fine and the bottleneck is the evaluation budget / cap slack (unused-memory shortlist recovers 100%); (c) the surrogate objective misranks near the caps.
- Strongest prior result: EvoPress (evolutionary non-uniform compression, provably convergent on dynamic compression), qEHVI batch acquisition; neither handles hard memory caps with coupled KV / pruning axes.
- Contribution if resolved: a search method, derived from the structure found, that reaches knapsack-level allocations under hard caps at matched evaluation cost and beats both baselines on fresh items.
- Evidence so far: E-0022 (uniform never reaches), E-0030 (profile rarity), E-0034 (unaudited: coverage worse than chance, cap proximity recovers all gain), E-0039 / E-0040 / E-0041 (method variants: kill / hold); E-0038 open.
- Retire when: a method wins the prospective trial, or the space is shown to hold no admissible config beating the knapsack (then the charter's §8 pivot is the user's decision).

## T-3 · Do axis couplings and context length change which allocation is best · active · opened 2026-12-07
- Question: the search treats W bits, K/V bits and ThinK pruning per layer and ranks at one length; do rotation-quantization-pruning couplings and the deployment length reorder allocations, so that a procedure frozen at short length or with independent axes picks wrong?
- Competing accounts: (a) axes and lengths separate (per-axis then combine, analysis/v5: Sobol first-order ≈ 0.99); (b) pruning removes rotated K-quantization noise and positional distance changes which layers matter, reordering allocations.
- Strongest prior result: ThinK (query-driven channel pruning), KIVI, PoSE (position-skipped training), arXiv:2611.29664 (position-skipped indexer distillation); none tests allocation ranking transfer.
- Contribution if resolved: one procedure valid across lengths (D-007) or a proof that per-axis / short-length search is safe.
- Evidence so far: E-0036 (hold: joint K-bits x prune gain 0.54 with or without the mask), E-0037 (kill: transfer ratio 0.998), E-0035 open (skipped-position calibration), E-0028 (hold).
- Retire when: a prospective test shows rank transfer (Spearman > 0.6) across 16K-128K with independent axes, or a coupling-aware procedure beats the baselines.

## T-4 · What has to be kept precise when part of the memory is recurrent state · active (CHARTER §1 main topic, user 12-09) · opened 2026-12-08
- Question: in hybrid models (few full-attention layers + many linear-attention / SSM layers) the memory a long context costs splits into a KV cache that grows with length and a fixed-size recurrent state that every later token reads through a recurrence; how should bits be split between weights, KV cache and recurrent state, and does an allocation rule built for Transformers (per-layer sensitivity, knapsack, FP16 fidelity) transfer?
- Competing accounts: (a) quantization error in the recurrent state compounds over the recurrence, so state precision dominates at long context; (b) the few full-attention layers carry retrieval, so their KV precision dominates as in Transformers; (c) per-layer sensitivity transfers unchanged.
- Strongest prior result: to be filled from the literature reader / first scout batch (state / SSM quantization papers: Quamba, MambaQuant and hybrid-model KV studies).
- Contribution if resolved: an allocation rule for hybrid models (where bits buy accuracy) tested against the strongest published hybrid / SSM quantization and allocation methods at matched memory (user 12-09: knapsack / grid are Transformer baselines only; hybrid baselines come from the literature, proposed to the user).
- Evidence so far: E-0047 hold (feasibility; C-0145 parked); E-0049 win (feasibility: faithful GGA > uniform at equal bytes); E-0050 kill (DIR allocation loses to GGA, C-0146 refuted, G-0165); E-0049 kill at exact equal bytes (pivoted GGA loses to uniform, +0.0070 NLL; no-pivot GGA wins -0.0086, unregistered): published GGA gains partly buy bytes.
- Retire when: the user drops D-024, or a test shows Transformer allocation rules transfer with no loss.

## Retired

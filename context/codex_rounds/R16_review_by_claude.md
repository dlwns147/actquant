# Claude's review of R16_codex.md (order: rules -> ledger -> literature -> derivation)
Observations: stronger and broader than mine. New to me and accepted:
- O5: ICL at 5.762, first-token top-1 1.000 for both, knapsack higher full-span lp on all four ICL tasks, 38 vs 5 uniquely correct with zero length difference. The decision sits in answer IDENTITY, not onset.
- O8 / O9: 162 / 175 of 200 batches improve no budget. Final picks at the target budgets arrived in rounds 149-174, and those late arrivals were the losses.
- O4: every historical 128K box pick overspent.
- O3 per-budget concentration (Llama recall +22 -> +44; Qwen3 recall +4 -> -32).
These come from existing configs only (logit pass c, archives), so the rules are OK.
Rules check:
- H1 (worst-renaming loss) and H2 (premise-supplied error R_sup) both need a 'benchmark-free decision with a known answer', i.e. CONSTRUCTED calibration tasks.
  - Admissible only if the task generator is fixed a priori and is not shaped by the verdict families (R8 / R14 lesson: building ICL-like calibration BECAUSE ICL failed is benchmark targeting).
  - H1 is motivated by O5 (ICL), so this risk is live. The name set, demonstrations and decision rule must come from a principle (exchangeability), not from TREC / banking.
- H3 is an efficiency criterion. It cannot address the downstream loss, and Codex says so.
Ledger check:
- H1's nearest rows are C1 / C2 rule-induction and semantic-binding probes (closed: synthetic invalid, semantic failed, C2 12/19). Codex's distinction holds: a renaming bijection with the SAME evidence and majority isolates name preference from decision failure, which C1 / C2 never did. The same population of synthetic tasks failed before for transfer, though, so the prior is low.
- H2's nearest rows: context-response R, crossed-context M, attention flips (closed). Supplying sufficient premises is a new intervention.
- H3's nearest row: R1 decision-focused acquisition (proposal only) and R11 certificates (incremental).
Literature: verified ids (2407.09141 accuracy-is-not-all, 2305.08298 symbol tuning, 2510.05381 context length hurts despite perfect retrieval, 2505.23416 KVzip, 2502.04420 KVTuner, 2403.09570, 2410.06333). G2's use of 2510.05381 (long inputs hurt even with perfect retrieval) is a strong anchor that my H-C lacked.
Derivation:
- H1: the worst-renaming log loss is well defined. Normalizing over the legal complete answers is right; it avoids the first-token problem of O5.
  - Missing: why name preference should be ALLOCATION-dependent. That needs a mechanism, e.g. quantization noise in MLP value vectors biasing frequent label tokens (my H-B frequency hypothesis is a candidate mechanism for H1).
  - H1 and my H-B may be the SAME phenomenon seen from two sides: H-B rare tokens, H1 name priors. This overlap is worth a joint test.
- H2: R_sup's sign predictions are clear. The intervention risk (salience, giving the answer away) is acknowledged.
Disagreement / convergence: mechanism overlap with my R16 is partial (H-B ~ H1 answer-prior; H-C ~ H2 length). There is no overlap on my H-A (depth propagation) or on Codex's H3. Ranking disagreement: I rank depth propagation first; Codex ranks answer-name preference first. Codex's ranking is better supported by O5 (a measured, saturated-first-token regime); mine rests on external evidence (2608.11786) and on O6 only.

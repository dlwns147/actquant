# Claude's review of R15_codex.md (order: rules -> ledger -> math)
Rules: OK. Uniform draws by hash permutation, the knapsack / grid unchanged and only as comparators after the draw, verdicts only judge, no new metric, all documents, one procedure per model and length.
Ledger: correct and complete on what is known. The Nov 26 cross-fitted headroom, basin / MAD, genome search and the Llama positive cells are cited. The point that zero winning FINALS cannot distinguish a barren archive from a selector that discards winners is right and was not made before.
CONVERGENCE FLAG: my sealed R15 proposal is the same core idea (a metric-free uniform sample with verdicts to measure attainable headroom). Mechanism overlap 1/1. By PROTOCOL rule 4 this needs an outside challenge. The data, not anchoring, drove both of us there (R14's oracle ceiling), but the flag stands.
Where we differ (and where each is weaker):
1. POPULATION.
   - Codex samples the J-search ARCHIVE. That tests 'did the selector discard winners the generator visited?'. It cannot test whether the space holds winners off J's basin, because the archive is J-shaped (50x200 acquisition concentrates near the J front).
   - I sample the feasible SPACE (product + genome). That tests the space, but uniform feasible draws are mostly far from the frontier, so the tail is thin.
   - Both questions matter. The archive one is cheaper to make decisive and closer to the method.
2. INFERENCE.
   - Codex's design-based hypergeometric witness bound needs no model. With 36 draws it excludes a 10 % prevalence at Bonferroni 95 %.
   - My GPD extrapolation to best-of-10^4 from 12 draws is model-dependent with a wide interval: Codex's is the sounder inference.
3. COST.
   - 450-650 A100-h is not proportionate. The A100 queue already holds 300+ jobs, and the question is binary (are witnesses common?).
   - A sequential design keeps the inference valid at a fraction of the cost: draw in blocks of 12, stop at the first confirmed witness or after 36. This is NOT racing: every draw gets the full verdict, and only the number of draws is sequential.
   - Run the verdicts and RE-RUN s0le / grid / knapsack on L40S, the same GPU type as the draws, as Codex itself asks for the controls. That avoids the A100 queue.
4. Yardstick: agree. The witness definition must also carry the per-task vector, so that a macro witness bought with a recall loss is reported as a trade.
Decision proposal: Codex's archive-population design (hypergeometric, witnesses vs both baselines >= 0.51), sequential blocks of 12 per target, on L40S with re-run baselines, 5.155 and 5.762. If zero witnesses after 36 per target, run my space-population block (12 + 12 product / genome) as the second question.

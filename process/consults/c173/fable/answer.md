**Correction first.** Check A kills my round-1 method (closing-hazard gain G_u) and Opus's E_u and Gemini's λ_t with it. Codex's framing — value the continuation a cut induces, ending minus changed answer — is what check C implements, and I converge on it.

**1. Is C an acceptable basis?**
It is acceptable as the goal, but not yet shown to be label-free.
- **What follows from the goal:** "ends within memory AND gives the uncut model's own answer" follows only if the reference is the uncut model at unlimited length. At equal length the reference itself scores 22, so the value rewards being unlike it.
- **Why it is still right answers under another name:** on these items the uncut model is always right when it ends. Only items where it ends wrong can separate the two, and there are too few (1–3 %).
- **Nearest work (from memory, verify):** answer-flip fidelity for compressed models (Dutta et al. 2024, "Accuracy is not all you need"), and early stopping on answer convergence (Dynasor/certaindex).
- **Consequence:** the value is not new as a metric; any contribution must be in how it prices units.

**2. From C to single units and moments**
It cannot be done from free text. W's gain is 54 points over 162 heads, about 0.3 point a head, while one arm of 200 texts has a standard error near 3.5 points. A unit therefore needs a given-text proxy (question 3).

- **Estimator:** for each group g (layer × half-life bin × width), one teacher-forced replay gives two numbers:
  - a_g = mean entropy change at tokens where uncut max p < .5;
  - c_g = mean entropy change at tokens where uncut max p ≥ .9.
- **Online:** π_t is this text's share of sure tokens over the last 512, from the model's own max p.
- **Decision:** lower g early iff π_t·c_g + (1−π_t)·a_g < 0; otherwise follow X's queue. This has no fitted weight.
- **Puzzles:** grid and JSON stretches have high π_t, so the c_g term blocks the cut.
- **Cost:** about 48 groups at roughly 1 GPU-hour each, so 25–50 GPU-hours. That is only justified if question 4 passes.

**3. One quantity that predicts B**
ΔH(arm, bin) = E[H_cut − H_uncut | uncut max p in bin], taken at the unsure bin (<.5) and the sure bin (.9–.99).
- **Shortening:** a negative unsure-bin value means the cut model commits at branch points and writes fewer reopenings.
- **Puzzle damage:** a positive sure-bin value means copy errors (wrong grid, missing comma).
- **Predictions:** W is −/+. D is − at unsure and strongly + at sure (it closes 57 % but puzzles fall to 12). C is ≥ 0 at both.

**4. Cheapest decisive test**
- **Step 0 (0 GPU-h):** compute ΔH on the replays on file for the ten arms.
  - Kill if Spearman(−ΔH_unsure, share that closes on maths) < .75.
  - Kill if Spearman(ΔH_sure, puzzle value lost) < .75.
  - Kill if the break-even is not separated. For W it is π* = .075/.158 ≈ .47; measured π must be below it on maths thinking and above it on puzzles.
- **Step 1 (about 1.5 GPU-h):** take one new arm, the slowest half of W at 2 bit. Forecast its closing share from its replay ΔH, then run it free. Kill if the forecast is off by more than 15 points.
- **Forecast:** the two correlations pass, though six of the ten arms are near-null, so only W, D and C carry them and the evidence is thin. The break-even fails, because sure tokens are most of any text and π will exceed .47 on maths too. Overall chance of passing is about 30 %. If the break-even fails, the rule needs a fitted weight on three informative points, which is fitting noise.

**5. If step 0 kills: STOP**
The bits-only, one-text setting then has a finding (cuts change what is written, hence the bytes needed) but no method. Ranking of the changes of setting:
1. **(b) Memory shared between texts.** An ended text frees bytes for the others, so "ending" gets a value derived from the goal and not set by hand. The 55 % of maths texts that never end make the stakes large.
2. **(c) Widths that may go up again.** B shows W's gain (commitment) and its loss (sure-token copying) sit in different phases, so precision could be restored for the answer. The risk is that 2-bit loss is irreversible and a phase detector becomes a hand rule.
3. **(a) Token position as a unit.** It attacks the 71–95 % of damage that is KV, but the field is crowded and it leaves the state–length coupling aside.
4. **(d) Finish X on a second model.** Solid engineering, no method contribution.

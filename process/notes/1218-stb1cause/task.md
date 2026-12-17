# Analysis note (cause analysis after two failed variants): can repeated same-direction codec injection into slowly decaying directions be excluded ex ante?
Basis: Codex Result reading reading_p2.md (E-0143 p2), its `next` verbatim: one cause analysis, no replay. For h29 at 4 bits (the most
favourable cell), on stb1's admissible inputs that repeat the same unit key, derive the projection of the GGA+PW-S8 codec injection onto the
space orthogonal to the key, for every prefix of one PW-S8 period (A acts as a*I there). Find either a structural condition on the same
admissible input set that bounds the accumulation of that projection, or an implementable counterexample that produces repeatable
same-direction injection. Track the prefill error E_0 and the later J contributions separately. First record the exact suffix-sum lower
bound from p6's 512-token maxima and p1's J_max / s_min, which closes the "tighten only the transition norm" path.
Two failed variants so far: feature-region intervals (p1/p5.md: no region below lambda, 2.8x) and windowed transition norms (p2/p6.md: K_T >= 111 > sqrt(99)).
Decision: (a) a pre-justified injection condition changes the 10x decision of at least one cell at all prefixes -> fix that condition and
cell, decide whether a held-out check is worth running; (b) an implementable counterexample or no verifiable prior constraint -> close the
STB-1 certification path, Eq. 8 stays the comparison baseline, the state line needs a new candidate.
Held-out heads (19,14), (19,15), (22,16), (22,17) are not to be used. User rule D-138: experiments only when the modeling needs them.
Facts here: p5.md, p6.md, p6_win.json, stb1_derivation.md, stb1_review_3.md, reading_p1.md, reading_p2.md, E-0142_report.md.

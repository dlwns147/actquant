# Consult: beyond the gradient for accumulated state error; and dither in the cost
The user's questions and the PI's stated facts are in question.md. The PI answers separately, blind to yours, then compares.
Read-only; answer in Korean, plain terms. Files: question.md, finding_gate1-3.md (cost gates), check_c2.md / check_c3.md (Codex checks:
what is not established), E-0178_report.md (B1/B2 PoC + confirmation), E-0177_report.md, E-0176_reading.md (causal state restore),
E-0173_report.md and E-0175_report.md (quad vs nearest vs SR/Weyl), hybrid_memory_model.md, RESEARCH.md, CHARTER.md (grep G-80, G-89).
Give:
1) Gradient-free ways to (a) predict how per-head state-quantization error accumulates over long decoding in a GatedDeltaNet head
   (e.g. linear-recurrence noise gain / H2 norm from gate statistics, Lyapunov / contraction, rate-distortion) and (b) measure whether
   it harms the output (restore / patching with random head groups + regression, finite-difference forward perturbation, others you
   know from any field; name the nearest prior work). For each: the equation, what is measured, GPU-h on this setup, and how it
   reduces to or differs from GGA Eq. 8 / STEP / PACE.
2) Which one to test first, and the held-out check that would falsify it before any DP (16 measured plans exist but were already used
   to pick variants: say what new truth is needed and its cost).
3) Dither: should the cost model price quad (subtractive dither) rather than nearest? What does dither change in the error model
   (bias vs variance, correlation over time, accumulation), and does the gate need a new truth measured under quad? Cheapest valid design.
4) The strongest reason your top pick fails. Disagree with the PI's facts where the files do.

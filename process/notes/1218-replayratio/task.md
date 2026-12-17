# Analysis note: what does the replay / one-step price gap decide for the state cost model?
Basis: Codex Result reading process/notes/1218-replayratio/reading.md (E-0139 p3), its `next` verbatim:
derive which part of the replay / one-step gap comes from (a) the numerator moment gap (actual codec-state weighted moments vs the
independent-injection proxy) and (b) the denominator cross terms (signed temporal cross terms, initial prefill contribution);
specify the minimal weighted aggregates the A6 moments need for the named h1/h29 4<->6 bit swap at the same 2K adjoint; distinguish
p4's complete and truncated windows; give, as equations, the conditions under which those aggregates make a width decision
different from Eq. 8.
Decision: whether srp1's replay price is adopted for testing (a pre-stated width choice that differs from Eq. 8 under the same
adjoint), or Eq. 8 stays and the replay price is recorded as non-identifiable from stored aggregates.
Also state (one section): whether the four diverging heads (19,14), (19,15), (22,16), (22,17) can be predicted ex ante (before
generation) from quantities in these facts, and what minimal quantity would predict them.
Facts (files here): e139_p3.md (A6 check: ratios off 1-a^2 by 18-690x, width-dependent; divergence in 4 heads), e139_p1.md,
e139_p2.md, e138_p4.md (horizon reversals), E-0142_report.md (L22 H16 3,824x), e140_p1.md, srp1_derivation.md, srp1_review_3.md.
User rule D-138: experiments run when the modeling needs them.

# Analysis note: at K3 KV, can write cancellation or finite read response reorder an equal-packed early/late state width exchange at 7 MB beyond Eq. 8?
Basis: Codex Result reading reading_E-0144-p1.md (E-0144 p1), its `next` verbatim: one bounded derivation note. From p1's stored clean / OP
head x width costs and plans (experiments/E-0144/results/, paths in e144_p1.md), nominate, independent of generation scores, one equal-packed
early-late width exchange comparable on both draws. On that exchange, with the same two widths' residuals and a common zero-injection trace,
define (a) the centered dense vs K3 read difference with writes fixed at equal paired output, and (b) the extra difference from allowing the
real K3 writes with the read condition fixed; keep their interaction as a cross difference. Before comparing with Eq. 8, derive the
condition that puts them in the same unit; under it, give an upper bound on the term that could exceed the cost gap, or name the unverified input.
This is also C-0174 (scout K2, both re-gates PARK) on paper first: its feasibility probe (32 dev prefixes, <= 8 GPU-h) runs only if this note
shows a term that can exceed the exchange's Eq. 8 cost gap.
Facts: e144_report.md / e144_p1.md (OP-Eq8 vs clean widths differ on 4.2% / 3.3% of heads; bit shift 0.01-0.02), oMK7_candidates.md (K1, K2),
regate_K2_*.md (missing facts and designs), e139_p4.md (L21 h1/h29 4<->6 contrast).
Decision: (a) a term can exceed the gap -> run the C-0174 feasibility probe on that exchange; (b) bounded below the gap or no feasible exchange
-> close C-0174 (Eq. 8 stays at K3), file the read/write split as a diagnostic. User rule D-138: experiments only when the modeling needs them.

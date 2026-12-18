# Decision: reopen kmd1 (C-0175) for use despite the `known` verdict?
User (12-18 13:4x KST, question): "이미 알려져도 유용한 결과 내면 쓸수 잇눈거 아닌가" (even if already known, can't it be used if it gives a useful result?)
Facts:
- kmd1 review_1 verdict `known`: identities (Theorems 1, 3) hold generally; Theorem 2 (first-order signed metadata term = 0) only in the s->0 limit with unique extrema; decision content (E[dDelta]=0, N-2 interior terms, s^2/(2g)) already derived in V35K gates, drr1, k3b1. New: step-1 identity and "+-first-order term from ties only", which does not change the decision. Review: new decision content only if the tie-path head size is bounded by data and put into the step-9 exchange (A4: BF16 ties at extrema ~5%/end, judgment).
- Open checks named by the review: A4 tie rate per head on calibration K tensors (CPU, data in hand); A3 signed extremum bias on paired traces (GPU); A6 one exchange replay.
- Related: E-0147 p2 (one equal-byte state exchange changes outputs strongly, TV between plans 0.06, but not the distance to the fp32-state reference, +-0.0005); E-0146 W = 1.000.
- Current state pricing: 2K Eq. 8 (measured, GGA-style) — itself a known published method we use.
Options:
1. Keep closed: `known` + no prediction that changes an allocation; usefulness already captured (Eq. 8 stays).
2. Run only A4 (CPU, ~30 min): if tie rate x first-order size could move a feasible exchange beyond Eq. 8's margin, reopen with that head list; else stays closed.
3. Reopen fully (A3 + A6 GPU replays).
PI's proposal: 2 (cheap, decides whether "known" hides a usable correction).
Question: which option, and why; is there a use of kmd1's known content (e.g., as a codec fix rather than an allocation price) that the options miss?

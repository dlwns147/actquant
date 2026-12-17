# srp1 revision 2 (proof review verdict: gap)
rev_2/review_2.md (fresh Claude) rates the revision `gap`. Revise in this thread:
1. Each review point: adopted (where) or rebutted (why). Fix every step the review marks as not following.
2. What the review says is missing, from the facts here only (no experiment; user D-137):
   - a numerical prediction from the candidate price (C or D(xi)) on a NAMED swap, with uncertainty and the refuting result, beside
     Eq. 8's prediction on the same swap (not in-sample: do not pick the swap with the data used to score it);
   - an ex-ante criterion for low-width instability (which head/width blows up, from quantities available before generation),
     checked against E-0142's layer-22 head-16 fact as a held-out case;
   - a held-out check of one fitted constant.
3. New fact facts/e138_p4.md: the adjoint horizon (2K vs 4K, same cuts) reverses few equal-byte exchanges, reproducibly in both halves
   (3/164 >=4-bit p3 exchanges, 27/11,904 4<->6, 23/11,904 6<->8; median relative margin 0.04-0.06). Use it for the open horizon assumption.
Your final message is the whole revised derivation (same format); write no files.

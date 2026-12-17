# Task (from the E-0139 p1 reading's next, process/readings/E-0139-p1/reading.md)
Question: can deterministic GGA+PW rounding preserve a pre-existing same-key error through an overwrite that the unquantized
gated delta recurrence would erase, with an observable later read effect? Or does the replay/one-step price gap (130-270x) come
from repeated reference rounding coherently reinjecting the same error while replay + PW suppress fresh injections?
Do (reading's design): write the exact augmented transition (stored matrix, PW queue, scales, eviction, read/write order); couple
two reachable codec states differing by an earlier write, identical later inputs; for a normalized repeated key derive the
unquantized key-direction contraction a(1-beta) vs the paired logical-state difference through a full queue turnover; give the
rounding-cell inequalities for a surviving readable difference or prove contraction under explicit conditions; include the
no-overwrite counterexample; separate fresh injection from survival. Also: what the 130-270x scale gap implies for lht1's
per-token independent-injection model (C_T ~ T^2 / T tau) and for the prices used in E-0138/E-0140.
Facts: e139_p1.md, reading.md, lht1_review_1.md.

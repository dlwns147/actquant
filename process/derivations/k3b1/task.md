# Derivation k3b1: common-metric bridge and bound for the native K3 finite correction to an equal-packed early/late state width exchange (C-0174, D1 state model, deliverable: math)
Source: analysis note facts/note.md (1218-k3readwrite), its cheapest_check verbatim: "First derive or verify the common-metric bridge and
bound the matched response changes for the two heads and widths. A bound below the respective OP gaps of 0.002131 and 0.002772 preserves the
exchange ordering. Evidence that a correction can exceed the gap in the late-favoring direction opens the existing C-0174 feasibility probe."
C-0174 = scout K2 (scouts/261217-2320-oMK7), both re-gates PARK (facts/regate_K2_*.md).
Exchange: L1 h25 and L12 h6, byte-neutral 2<->3 swap on both draws; clean and OP Eq. 8 both keep 3 bits early; reversal needs > 32.8% (s0) /
36.4% (s1) reduction of the early OP gain in a verified common metric.
Question: (1) the condition (bridge) under which the native finite K3 correction (read term R, write term W, interaction I, anchor mismatch
M_D0 - M_OP; note section 2) is in Eq. 8 units; (2) an upper bound on the signed correction for this exchange from quantities available
without generation (codec metadata, mature-entry visibility, decay, residual norms), or the exact missing input; (3) reconcile with E-0128
p73 (facts/e128_p73.md: finite-JSD state costs in layers 0-11 shrink to x0.15-0.30 with K3 on), which, if it transferred to the common
metric, would exceed the 33-36% threshold; say whether and why it transfers.
Decision: bound below both gaps -> close C-0174 (Eq. 8 stays at K3), read/write split filed as diagnostic; a late-favoring correction able to
exceed a gap (or p73 transfers) -> the C-0174 feasibility probe (32 dev prefixes, <= 8 GPU-h) on this exchange. D-138: measurements only for
the derivation's assumptions.

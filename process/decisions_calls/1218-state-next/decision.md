# Consult: after V35K, what next for the STATE cost model (G-80/G-81)?
User (12-18 13:5x KST): "2k eq8은 gga 그대로인가? 아직 state quant modeling 더 좋은게 없나?" (Is 2K Eq. 8 just GGA as-is? Still nothing better in state quant modeling?)
Facts:
- 2K Eq. 8 = GGA's (arXiv:2610.39931) squared-gradient cost, same calibration form (WikiText-2, 2048-token sequences). Ours differs only in the allocator: per-head DP over menu {2,3,4,6,8} at an exact byte budget. Dev evidence: beats the GGA+PW rule at 7-9 MB (9.09 MB head +3.7+-1.2; 7 MB group +16..+19 MATH p12 dev). DEC-1217-d: gradient costs are not counted as OUR modeling.
- Cost-model alternatives tried, none beat Eq. 8: head JSD costs (p51/p64/p66), backward-free (E-0140, retired), 2-bit base (G-57), stride 1, 16K gradient (E-0138, C -18.75), srp1, stb1 (G-0173), OP-Eq8 (G-0174), drr1 (known), k3b1/C-0174 (PARK), V35K: kmd1 known (G-0176), tvs1 no TV reversal (E-0147 p2), K3 selector W=1 (G-0175).
- New facts: one equal-byte state exchange changes outputs strongly (plan-to-plan TV 0.06, W=1 over long outputs) but barely the distance to the fp32-state reference (+-0.0005 of 0.090); with K3 KV, state errors are ~100x first-order and heavy-tailed (E-0145); fp32 vs 7 MB state recovers +29.9 pt (E-0142); one head (L22 h16, 2 bit) state norm 3,824x fp32 (E-0142, cause untested).
- Frontier gap (process/frontier.md): no state cost model covers together correlated repeated rounding, scale-state feedback, cross-head interaction and generation horizon, at 2-4 b with bytes counted, beating GGA+PW and PACE.
Options:
1. New scout batch on the frontier gap with the new facts (Direction = this review; Codex picks areas).
2. Derivation on the E-0142 blow-up head (why a 2-bit head explodes; a stability term in the cost) — the largest measured effect.
3. Accept Eq. 8 costs + our DP as the state model; state contribution = allocator; move effort to KV (ksm1) and the joint split.
4. Other.
PI's proposal: 2 then 1 (the 29.9 pt gap and the 3,824x head are the largest unexplained effects; Eq. 8 squared-gradient cannot see a blow-up).
Question: which option and why; name any published state model stronger than Eq. 8 that we have not tested (PACE, LeapQuant error recursion, window-corrected Fisher).

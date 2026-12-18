## K3

**1. Cause.** A rival cause can produce the same WIN.

The case: the exchange promotes layer 22 head 16 (the E-0142 outlier, per pi_facts) from 2 to 3 bits. Promotion stops that head's scale–state runaway, the numerical failure arXiv:2610.15139 §5 removes by yoking the scale. The functional gain then comes from fewer writes frozen under a step that is too large (the freeze account of arXiv:2611.38968; write erasure in arXiv:2611.12127 §6). It does not come from inflation turning into lost response to later writes.

Every WIN clause can fire under this rival:
- The lower bound exceeds +3 against every listed comparator.
- Peak memory is equal (the 2↔3 swap changes zero payload bits).
- There is no retrieval loss, and throughput is unchanged.
- Build cost is lower (one exchange).

The rule cannot separate the causes because C_h is largest exactly where g_b is largest. Any selector that ranks heads by measured norm ratio ‖Ŝ‖/‖S*‖ freezes the same exchange.

The premise is also weak on our records. pi_facts lists that head at 2 bits in the best stored 7 MB plan (P73HX1017, 55.8 %) and at 6 bits in a 27.9 % plan (P138C). Across 20 plans its width does not track accuracy.

A second break is in the deployed path. The inflation was measured once, under the whole P52DB7 plan, where 26 of the layer's 32 heads are at 2 bits (pi_facts). K3 estimates g_b from a single-head replay on FP32-captured inputs. If the runaway needs quantized upstream heads in the closed loop, then g_b ≈ 1 in the replay and C_h prices nothing. Step 0 must reproduce the inflation on single-head replay first.

There is also a directives risk. Reads "timed at their actual PW reads" means scoring every token, which is stride 1 (rejected by D-151) unless the reads are strided at 16–32.

**2. Method.** The strongest omitted recipe is the stored plan P73HX1017 (55.8 %, E-0154 p1 table). It keeps the outlier head at 2 bits and is about 2 points above P69HG7.

The outcome that selects it: the K3 exchange on the DB7 base gains even +6 (about 52.7 %), still below 55.8. "Every eligible frozen comparator" then blocks WIN only if P73HX1017 is listed. K3 lists P69HG7 instead, so as written it can declare WIN against a plan that is not the best available.

A cheaper recipe K3 does not charge against: a norm-ratio selector with no response replay. That selector costs one shadow pass. K3 budgets a 32 GPU-h price table. If both pick the same exchange, there is a practical tie and the cheaper selector is chosen.

## K4

**1. Cause.** A rival cause can produce the same WIN.

The case: C_write is measured with K3 KV on (W4/K3 captures). On our records, KV-on noise shrinks the costs of state layers 0–11 by ×0.15–0.30 and leaves layers 12–23 unchanged (p73). That moved bits into layers 10–17, which is where the HG7 gain sits (+17.9 ± 2.2 over H7 from swapping those layers alone; p73).

Because K4 fits a whole independent DP plan, C_write can reproduce that band shift through readout-error size alone. All WIN clauses can then fire:
- Exchange sign same in both halves: yes, the band shift is systematic.
- Paired lower bound > 0 on 200 MATH items: the HG7 − DB7 effect was +6.9 to +8.3 (SE ≈ 2.2).

The cause would be KV-noise masking, not write distinguishability.

The cost also reduces to a known price. For read error σ_b, the misclassification rate is about Φ(−‖d‖/2σ_b), so the cost is about ‖d‖²Φ(−‖d‖/2σ_b), which is monotone in σ_b within a head. And d = y*(v_τ) − y*(v_{τ−1}) decays with lag (the queue holds 8, reads come at stride 32 over 512-token forks). Long-lag probes then sit near 50 % error at every width and are flat, so the width contrast comes from short-lag probes. That is a readout-error-magnitude price, the family of rwe1/lup1 and C_w (E-0154, ρ 0.681).

**2. Method.** K4's comparators are only Eq. 8 and GGA+PW. Omitted are the stored best 7 MB plans, P73HX1017 (55.8 %) and P69HG7 (53.4 %; E-0154 p1 table), and the cheaper whole-plan forced-token replay selector (0.715 vs 0.638; E-0155 p2).

The outcome that selects them: the C_write plan scores about 52 %. The lower bound over DB7 (46.7 %) is above 0, so K4's WIN fires. The practitioner should still deploy P73HX1017, a frozen plan with no build cost.

Uncharged cost: about 8 GPU-h of capture and replay per score build, against zero for a stored plan.

The first exchange also targets the outlier head as A. But that head is at 2 bits in the best plan (pi_facts), so an exchange that promotes it has no record-based support.

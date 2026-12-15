Status: I've read the prereg and the cited records. `related.md` is empty, so no comparator table or published numbers are on file, and I did not search the web. Here is the review.

**Review of E-0137 (round 1)**

The numbers below come from `acc_p12.md`, `acc_p18.md` and `obs.txt`.

**Evidence on the effect size**
- The first item set (p12, 120 items, 2 seeds) gave D82−G82 +5.0±2.4 and D93−G93 +6.7±2.8. These are winner-selected numbers, because D's plan was searched on that set.
- The second, fresh item set (p11 fresh120, 4 seeds) gave D82 − K3+G9 **+1.5±1.8** and D93 − K3+G20 **+4.4±1.7**.
- E-0136 p3 (state-only, same bytes) gave +4.2±2.3 at 9 MB state. At 12 MB it gave +2.9±2.2, and with 3 seeds +2.2±1.8.
- The 82 MB point uses about 9 MB of state, so the likely true gain there is about 1.5–3 pt.

**Issues**

1. **Power (D, blocking).** At n=240 items with 2 seeds, the paired SE is about 1.7 pt, scaling from the observed 2.4 at 120 items. The smallest difference detectable with 80% power at a 95% lower bound is about 4.8 pt.
   - The primary endpoint is the smallest lower bound over at least four pairs (D vs G and D vs PKG, at two budgets). The binding pair is D82−G.
   - If that gain is 2.5 pt, the chance that its bound clears 0 is about 30%. If it is 1.5 pt, the chance is about 20%. The registered outcome would then be "unconfirmed", which is the wrong call for a real but small effect.
   - The 3 MB match tolerance also adds noise. In p18 D82 sat at 77.5 MB against a target of 82, and G82 sat at 83.0.
   - The prereg's own gap between "win" and "kill" is narrower than its precision. Scaling the same test does not fix this.
   - The fix is a different estimand. Compare D only with the single strongest comparator, which is G. PKG is dominated in every earlier run, by 6 to 12 pt, so it adds no information. Make the 82 MB point a separate secondary claim. Or narrow the claim to 93 MB, where the evidence is +4.4 to +4.6 and the SE is 1.7.

2. **Guardrail threshold has no basis in the noise (D, blocking).** The RULER guardrail has 4 tasks × 50 items = 200 paired items with string-match scoring. Assuming a paired SE of about 2.5–3 pt, a point-estimate rule of "loss >2 pt defeats" gives these error rates:
   - A true loss of 1 pt is declared defeated about 34% of the time.
   - A true loss of 5 pt passes about 12% of the time.
   - Two plans give two chances at a false defeat.
   - The reference (K3+fp32) also has more memory than D, so the comparison is not matched.
   - Closure: register a one-sided non-inferiority test (upper CI bound of the loss ≤ the margin). Or state the SE from E-0106 and show that the rule separates 1 pt from 5 pt.

3. **Matching rule makes "inconclusive" the likely result (D, blocking).**
   - Required: each comparator's mean peak within 3 MB of D, and a miss makes the verdict inconclusive.
   - In p18, G82 was 5.5 MB above D82 (83.0 vs 77.5), G93 was 4.1 MB above (96.1 vs 92.0), and PKG93b was 2.3 MB above (94.3 vs 92.0). Plans frozen on the dev ledger are measured on different items, with peak depending on generation length.
   - A comparator that uses more memory than D only disadvantages D. Treating that as "unmatched" discards a conservative result.
   - Fix: make the tolerance one-sided. Require comparator peak ≥ D peak − 3 MB, with no upper bound.
   - Probe: the dev-ledger-versus-actual peak error on a held-out item set. Also count how many E-0118 pool items remain per length stratum after the exclusions. That would show whether 60 items per stratum exist.

4. **The "matched static cells for D1" condition is undefined (D, blocking).**
   - The win condition requires beating matched static cells, but no static cell exists at 82 or 93 MB.
   - The only static cell near those budgets is F3, at 121.5 MB. It is not matched, and D93−F3 was +3.8±2.8.
   - A K2 + GGA+PW cell is a possible static cell, but its peak is unregistered. Name the cells and their measured peaks, or drop the clause.

5. **ZebraLogic cannot support the secondary criterion (D, minor).**
   - It is mostly cap-limited: 157–195 of 240 runs hit the cap, and the E-0136 7 MB cells were 97–100% capped.
   - Peaks are 133–141 MB, so the MATH budgets are not what is being matched.
   - The registered rule, "within 2 pt of the best matched arm", is decided by SE ±3.

6. **Breakdown and recorded signals are missing (minor).**
   - The gap sits in items that hit the 16K cap (E-0136). In p18, D82 has 46 cap hits against 59 for G82, and n_gen falls from 8884 to 8059.
   - Register per-stratum accuracy, cap-hit counts and n_gen by arm. Without them the win could be a shorter-generation effect rather than state fidelity.

7. **Overlap with earlier work (V, minor).**
   - The primary comparison (D vs K3+GGA+PW) is the same estimand as E-0136, E-0128 p12/p13 and the p11 second set.
   - It is justified only as the locked confirmation of D1 at larger n. The prereg should say which decision it changes. After issue 1 it would be the 93 MB claim, and the 82 MB claim would stay open.

8. **Wall clock (minor).** The run exceeds the 4 h cycle with no staging. The smallest decisive first stage is MATH at 93 MB, D vs G only.

```review
ok_to_lock: false
issues:
  - {class: D, flip: "true +1.5..+2.5 pt gain at 82 MB reads 'unconfirmed/defeated' although D beats G; min over 4 pairs adds more", bound: "SE ~1.7 at n=240x2 seeds; 80%-power MDE ~4.8 pt; second-set D82-G9 = +1.5±1.8, E-0136 9MB +2.2..+4.2; P(bound>0) ~20-30% at the binding pair", issue: "Primary endpoint (min lower bound over D vs G and D vs PKG at both budgets) is underpowered for the expected effect; PKG pairs are dominated (6-12 pt) and add only multiplicity", closure: "Primary = D vs G only (strongest comparator), or 93 MB as the primary claim with 82 MB secondary; show MDE below the expected gain", fix: "drop PKG from the primary min; stage 1 = 93 MB D vs G", severity: blocking}
  - {class: D, flip: "true 1 pt guardrail loss -> 'defeated' ~34% per plan; true 5 pt loss -> 'pass' ~12%", bound: "200 paired items, string-match, paired SE ~2.5-3 pt vs 2 pt point-estimate threshold; reference K3+fp32 uses more memory", issue: "Guardrail is a point-estimate rule with no noise basis and can kill a real win or pass a real loss", closure: "One-sided non-inferiority test on the CI upper bound of the loss with a margin justified by the E-0106 SE", severity: blocking}
  - {class: D, flip: "verdict 'inconclusive' instead of win", bound: "p18: G82 +5.5 MB, G93 +4.1 MB above D (>3 MB); peaks measured on different items than the dev ledger", issue: "Two-sided 3 MB match requirement on comparators; comparators with more memory only disadvantage D", closure: "Make tolerance one-sided (comparator peak >= D peak - 3 MB). Probe: dev-ledger vs actual peak error on a held-out set, and remaining pool items per length stratum", severity: blocking}
  - {class: D, flip: "win condition unevaluable", bound: "only static cell near budget is F3 at 121.5 MB (unmatched), D93-F3 +3.8±2.8", issue: "'matched static cells for D1' at 82/93 MB are not defined or measured", closure: "Name the static cells and their measured peaks, or remove the clause", severity: blocking}
  - {class: D, flip: "ZebraLogic pass/fail decided by noise", bound: "157-195/240 cap hits, peaks 133-141 MB not at 82/93, SE ~3 vs 2 pt tolerance", issue: "ZebraLogic criterion cannot be decided at this precision and does not sit at the MATH budgets", closure: "Report as secondary only, or give cap-aware scoring and matched bytes", severity: minor}
  - {class: D, flip: "win read as state fidelity when it is shorter generations", bound: "D82 46 vs G82 59 cap hits; n_gen 8059 vs 8884", issue: "No registered breakdown by stratum, cap hits or n_gen", closure: "Register per-stratum accuracy, cap hits and n_gen by arm", severity: minor}
  - {class: V, flip: "no new action from outcome", bound: "same estimand as E-0136, E-0128 p12/p13, p11 second set", issue: "Primary comparison repeats earlier measurements; the decision it changes is not stated", closure: "State the D1 acceptance decision it changes; narrow to the claim the power supports", severity: minor}
```

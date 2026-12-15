Round 2 finds one blocking issue: the guardrail is underpowered and gates acceptance. The round-1 fixes (D93 vs G93 primary, one-sided comparator peak, static-cell clause removed, ZebraLogic report-only, breakdowns registered) look correct. I re-checked their arithmetic and thresholds.

- **Primary power.** SD 18.6 pp at 240 items × 4 seeds gives SE ≈ 1.2 pp and an 80%-power MDE of about 3.0 pp. That separates a +4.4 pp effect, and p1 shows at least 196 eligible items per bin. If the true effect shrinks to +2.5 pp (E-0136 at 12 MB gave +2.2 to +2.9), P(lower bound > 0) is about 67%. That is acceptable.
- **p1 probe.** It supplies the item counts and the dev-vs-measured peak errors that round 1 asked for.
- **Not checked.** `related.md` is empty (as in round 1) and I did not search the web, so I have no published-comparator table to check against.

**Issues**

1. **Guardrail gate (D, blocking).** Acceptance requires the stage-2 non-inferiority test to pass: loss + 1.645×SE ≤ 5 pp. The planned SE is 2.5–3 pp (200 paired items, string match), so 1.645×SE is 4.1–4.9 pp.
   - A true loss of 0 passes only barely, at about 4.5 pp.
   - A true loss of 1 pp passes only about 40% of the time (z ≈ −0.2 at SE 2.75).
   - A true D loss of 1–2 pp on 32K retrieval is plausible, since the state is quantized and the plan was frozen on MATH, not 32K.
   - So a real MATH win of +3 to +4 pp is read as "unconfirmed" more often than not. Meanwhile the defeat rule (loss lower bound > 5) can essentially never fire.
   - The guardrail also borrows the same fp32 reference peak as D93, but its SE is only "planned".
   - The 32K peak of D93 is not tied to "93 MB", so the match is unclear.

   Closure: either show the SE from E-0106 and a margin where a 1–2 pp true loss passes at ≥80%, or stop gating acceptance on the guardrail.

   Fix: accept D1 on MATH alone, and report the guardrail with its bound as a separate claim. Failing that, use a margin of 8–10 pp, which is what 200 items can resolve.

2. **D peak window (D, minor).** "D within 3 MB of 93 MB" is two-sided on D. A D plan that lands below 93 MB (p1: D82 at −4.7 MB, D93 at −1.1) uses less memory than G and only disadvantages D. Declaring it "unconfirmed" discards a conservative win. Fix: require D ≤ 96 MB and G peak ≥ D peak − 3 MB. A D peak below 90 MB is then a stronger result, not a failure.

3. **Claim scope (V, minor).** Both arms use the same K3 KV, so stage 1 tests only the state contest (DP vs GGA+PW rule). That is the "state contest" named in D-126. It does not test the claim that the best KV:state split moves with memory and output length, or a joint allocation against PM-KVQ, the published KV allocator. PM-KVQ is only report-only at seeds 0/1. The prereg should say that "D1 accepted" means the state-allocation contest at fixed K3 and a single 93 MB point.

```review
ok_to_lock: false
issues:
  - {class: D, flip: "a real MATH win (+3..+4 pp, memory qualified, lower bound >0) is registered 'unconfirmed' because the stage-2 guardrail does not pass; 'defeated' on guardrail essentially unreachable", bound: "200 paired items, planned SE 2.5-3 pp, so 1.645*SE = 4.1-4.9 pp against a 5 pp margin: true loss 0 passes only at ~4.5, true loss 1 pp passes ~40%, true loss 2 pp ~15%; D plan frozen on MATH, applied to 32K RULER", issue: "Acceptance of D1 is gated on a non-inferiority test whose margin is about the size of its own one-sided bound, so it cannot confirm a true loss of 1-2 pp; the SE is planned, not measured, and the 32K peak match of D93 vs the fp32 reference is not tied to 93 MB", closure: "SE measured from E-0106 rows and a margin at which a 1-2 pp true loss passes at >=80%; or guardrail not gating the MATH acceptance", fix: "accept D1 on stage-1 MATH alone and report the guardrail bound as a separate claim; or use a margin of 8-10 pp", severity: blocking}
  - {class: D, flip: "D93 measured at e.g. 89 MB (below target) wins on MATH but is registered 'unconfirmed'", bound: "p1: D82 ledger->measured -4.7 MB, D93 -1.1 MB; two-sided 3 MB window on D", issue: "Two-sided peak window on D penalizes lower-memory D, which only disadvantages D", closure: "One-sided D <= 96 MB with G >= D - 3 MB", severity: minor}
  - {class: V, flip: "'D1 accepted' read as the joint KV x state claim when only the fixed-K3 state contest at 93 MB was tested", bound: "both arms K3 KIVI g128; PM-KVQ report-only seeds 0/1", issue: "Registered action is broader than the tested estimand (D-126 claim: best split moves with memory/length vs fixed-split controls)", closure: "State that acceptance covers the state-allocation contest at K3, 93 MB only; the joint-split claim stays open", severity: minor}
```

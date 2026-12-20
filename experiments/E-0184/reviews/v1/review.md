1. **A failed swap is insufficient grounds to stop the head search.** E-0176 already attributes 95% of excess MATH caps and 91% of excess Zebra caps to state restoration at K3. A late swap leaves earlier state-induced errors in the attention cache. Include an early sustained FP32 restoration as a positive control before interpreting a null rescue. If only early restoration works, investigate accumulated downstream damage. (`E-0176/report.md`, `step.md`)

2. **The lost-update restoration has the wrong sign as written.** With \(e=Q(s+u)-Q(s)-u\), restoration must subtract \(e\) from the quantized increment. Also, if \(Q(s)=s\), this restores the entire increment, including rounding and clipping errors. Isolate genuinely lost updates with an explicit mask and verify the intervention numerically. (`step.md`, Exp 2)

3. **The stopping criterion needs a measurable threshold.** Define the minimum paired rescue and reverse-harm effects that advance each symptom independently. Treat 1K branches as screening observations, with a prespecified subset continued to 16,384 regardless of early improvement. Earlier records show even 8K changes comparison signs. (`step.md`, `process/goal_sources.md`, G-110)

4. **Keep benchmark diagnosis separate from cost selection.** The plan uses benchmark trajectories to decide whether to search heads and potentially which components enter \(C_h(b)\). Confirm those decisions independently on non-benchmark histories before locking the cost. (`CHARTER.md` §2, `process/goal_sources.md` G-89, `step.md`)

5. **The proposed output only partially answers G-80.** A causal component identifies what to measure. Establishing a width cost additionally requires showing that its predicted marginal damage tracks actual single-head width changes under the intended codec. Include a small matched-width perturbation test on fresh histories. (`process/goal_sources.md` G-80, G-81, G-107, `step.md`)

6. **Prioritize the format mechanism independently.** E-0178 found 435 of 593 wrong finished B2 Zebra answers omitted the required object, versus 2 of 20 for HX1017. Test rule retention on finished histories even if the termination intervention fails. Restricting Exp 3 to the winning termination head group could miss a separate mechanism. (`E-0178/report.md`, `step.md`)

```text
points: [
  Add early sustained restoration before interpreting a null swap.
  Correct the residual sign and isolate lost updates.
  Prespecify symptom-specific advancement criteria and full-cap checks.
  Keep benchmark diagnosis separate from cost selection.
  Validate predicted marginal damage against actual width changes.
  Investigate format retention independently of termination rescue.
]
would_start: yes after adding the early sustained restoration positive control to Exp 1
```
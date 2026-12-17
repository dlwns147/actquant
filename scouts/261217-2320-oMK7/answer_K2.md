## K2

**Title**  
Does compressed KV change which recurrent-state errors matter when the injected error is held fixed?

**Root question**  
At fixed K3 and equal state bytes, can reading compressed attention memory reverse which Gated DeltaNet head should receive a 2→3-bit promotion when the injected errors are identical and later KV writes are clamped?

**Contribution**  
The original decision is whether state allocation needs a cache-read correction beyond pricing the errors the deployed codec actually injects. The consequential rival is that K3 changes the injected errors themselves. If the same errors reverse the preferred promotion when only the attention response changes, allocation needs to account for that response. A margin reversal alone cannot select a deployment recipe.

**Source type**  
Bridge.

**Source**  
E-0128 p73 motivates the early-to-late exchange. Under K3, measured prices in layers 0–11 fell to 0.15–0.30× while later layers changed much less. The bundled layer transplant does not identify the cause. E-0082 limits the claim to a low-width exchange and gives no reason to revive generic pricing of the KV-carried tail. *Compute, Commit, Retrieve* motivates clamping later writes. *Exact Finite Attention Responses From RoPE Derivatives* supplies precedent for evaluating the attention response exactly while checking downstream approximation separately. [Compute, Commit, Retrieve §§4–5](https://arxiv.org/html/2612.23920v1#S4), [Exact Finite Attention Responses From RoPE Derivatives](https://arxiv.org/abs/2609.14127).

**First pass**  
Same field decision. The attack showed that the original KV fork changed the state perturbation as well as its readout. The repaired fork makes the two perturbation tensors explicit inputs and reuses them byte for byte.

**Thesis**  
State-side D1, frontier rows 1, 7 and 8. K3 and the GGA+PW codec stay fixed in every deployment arm.

**Hypothesis**  
At an actual PW write, start from one saved pre-rounding state and compute both decoded errors, \(r_2\) and \(r_3\). Inject those same tensors at that head and time in both read conditions. Hold all later quantization injections to the same recorded tape and clamp subsequent KV writes.

At a downstream attention read, let \(q_0\) and \(a_0\) be the query and attention output on a common zero-injection trace. Replace the attention output by

\[
a_0 + A_\kappa(q)-A_\kappa(q_0),
\]

where \(A_\kappa\) uses either dense or K3 representations of the same mature entries, with the same recent tail and masks. Both operators produce \(a_0\) under zero injection, so swapping them cannot move the reference trajectory. They can change how a perturbed query reaches the output. Use the actual softmax for this finite response. Verify any downstream linear approximation against exact finite continuations, or use the exact continuations for the nominated exchange.

For the deployment method, use a single K3 answer-margin adjoint to nominate byte-neutral promotions for finite reranking. Reprice those exchanges with **native K3** residuals and exact attention responses. Lock the resulting allocation before verdict scoring. A matched-budget control uses the same residuals, adjoint, shortlist and solver with ordinary linear margin pricing. It can capture improvements due to conditioning on the injected error alone.

**Rival**  
The attack’s injection-only case gives early and late promotion gains of 1.3 and 1.0 on dense, then 0.8 and 1.0 on K3 because the early injected tensors change. With the dense donor tensors frozen, this case predicts 1.3 and 1.0 in both centered read conditions. With the K3 donor tensors frozen, it predicts 0.8 and 1.0 in both. Thus it can reproduce the native fork reversal and pass packing and clamp checks, but it fails the fixed-donor reversal. A later-write-only account likewise fails if the reversal survives the write clamp.

The strongest local deployment rival is exact deployed-path K3 Eq. 8 with the same codec, `{2,3,4,6,8}` menu, head DP and calibration budget. Keep the native-residual margin control as a third recipe. A single plan that wins across both long reasoning and retrieval beats a plan that gains only on the former. Also retain any packed, byte-eligible GGA+PW, PACE, STEPQuant or ReplaySSM recipe that satisfies the same endpoints. Reuse compatible released plans or calibration artifacts at their import and verification cost. Charge calibration and reproduction only when needed. Published rows can establish baseline fidelity, but cannot substitute for an equal-peak comparison on these units.

**Estimand**  
At a prespecified answer read, the K3-minus-dense change in the recovered-margin difference between two pack-identical promotions, with the residual donor fixed. Repeat with the other donor to test whether the read effect depends on the error direction.

**PoC**  
Nominate one feasible early–late pair on separate non-verdict calibration data. On 32 fresh task-format prefixes, cross the dense and K3 read operators with the two recorded residual donors. Within each donor, hold both width tensors, their injection sites, the subsequent error tape and the KV-write clamp fixed. Require a zero-injection null and check that the two promotions have identical packed peak and dispatch. A reversal requires opposite paired signs for the early-minus-late gain under the two read operators. Both signs must clear sampling uncertainty and any downstream approximation bound. Report a donor-dependent result at that scope.

This is cheaper and more specific than clamping all recurrent inputs, which can cut paths through which a changed attention response would otherwise reach the answer. Logging residual norms is a useful smoke check, but equal norms can conceal a change in direction or timing. The missing feasibility fact is whether any pack-identical exchange clears the paired sign test and disagrees with deployed K3 Eq. 8. If none does, retain Eq. 8 at this budget and end the read-correction branch. An injection-only result could motivate a new question about residual prediction.

**Win/kill**  
At the 7 MB state target, compare locked recipes on fresh final-answer correctness with fixed W4, K3, the normal sampler and the 16,384-token cap. Require packed-peak parity and the prespecified long-input retrieval guardrail. The finite-response allocator ships only if the simultaneous paired 95% lower bound exceeds **+3 percentage points** against every eligible rival at matched cost, including the native-residual margin control. Charge setup, calibration, selection and serving costs to the recipe that incurs them.

A rival that clears the same requirements ships instead. If the interval establishes practical equivalence within ±3 points, choose the cheaper qualified recipe. A valid upper bound below +3 against any eligible rival retires the claimed useful gain at this budget. An interval crossing the decision boundary leaves the incumbent in service and the comparison inconclusive. A failed packing or baseline-fidelity check leaves the comparison unqualified.

As a deployment counterexample, suppose the finite-response plan beats Eq. 8 by 5 points, passes retrieval and matches peak bytes, while the cheaper native-residual control matches its accuracy and retrieval. The earlier two-arm comparison could fire. The repaired rule fails the required +3-point lower bound against the third recipe and selects the cheaper control.

**Secondary**  
Use the donor crossing to diagnose an injection effect, and the fixed-donor contrast to diagnose a read effect. An open-write replay can check whether the effect survives native decoding. None of these mechanism reads enters the deployment WIN.

**Arithmetic**  
Two donors × two read operators × two heads × two widths gives 16 forward equivalents per prefix, plus zero-injection controls. At 18 equivalents and 32 prefixes capped at 16,384 tokens, the upper bound is 9.44M token evaluations. At the unverified planning rate of 1,000 evaluations/GPU-s, forwards cost about 2.62 GPU-h. Reserve up to 8 GPU-h with diagnostics and adjoints, subject to smoke timing. With 32 independent prefixes, a single paired sign interval has a half-width of roughly 0.36 paired standard deviations before multiplicity adjustment.

At 1,200 independent verdict items and 25% discordance, an unadjusted paired interval has a half-width of about 2.8 points. An observed gain would therefore need to exceed roughly 5.8 points to clear the +3-point lower bound, with more separation for multiple comparisons. Four full-cap arms would cost at most 78.6M generated tokens, or about 21.8 GPU-h at the planning rate before calibration and retrieval. Confirm eligible item count, discordance, timings and the number of qualified arms before committing the verdict budget.

```repair
repair:
- id: "K2"
  answers:
  - "The KV fork changes the injected error -> Cross the dense and K3 residual donors with the two read operators. Within each contrast reuse the full error tensors at identical sites and times."
  - "The original remainder omitted injection changes -> Hold the injection tape fixed and preserve the common zero-injection trace. Measure the finite read response directly and check any downstream approximation on the nominated exchange."
  - "The p73 band pattern fits either cause -> Treat p73 as motivation. Require a fixed-donor reversal with later writes clamped before drawing a read-side conclusion."
  - "A residual norm check can miss direction changes -> Match tensors and timing, and include zero-injection controls."
  - "A cheaper residual-only recipe may deliver the same deployment result -> Require the minimum useful paired gain against that recipe and every other eligible rival. Select the cheaper qualified arm on practical equivalence."
  changed: "Intervention and deployment test. The read operator is centered on a common baseline, the injection donor is crossed independently, and native residual pricing has its own matched comparator."
  dropped: ""
```

```searches
searches:
- query: "Exact finite attention responses and fixed-baseline path patching for separating a perturbation source from its downstream readout"
  where: "Web search and arXiv abstracts"
  hits: ["arXiv:2609.14127 Exact Finite Attention Responses From RoPE Derivatives", "arXiv:2403.00745 AtP*: An efficient and scalable method for localizing LLM behaviour to components", "arXiv:2304.05969 Localizing Model Behavior with Path Patching"]
  open: "These provide finite attention calculations and path interventions. They leave open whether a frozen state error reverses a Gated DeltaNet width exchange under packed K3."
refs:
- {id: "arXiv:2609.14127", title: "Exact Finite Attention Responses From RoPE Derivatives", url: "https://arxiv.org/abs/2609.14127", checked: "2026-12-17"}
- {id: "arXiv:2403.00745", title: "AtP*: An efficient and scalable method for localizing LLM behaviour to components", url: "https://arxiv.org/abs/2403.00745", checked: "2026-12-17"}
- {id: "arXiv:2304.05969", title: "Localizing Model Behavior with Path Patching", url: "https://arxiv.org/abs/2304.05969", checked: "2026-12-17"}
papers:
- {id: "arXiv:2609.14127", title: "Exact Finite Attention Responses From RoPE Derivatives", date: "2026-09", result: "Reports 95.36–96.52% sign accuracy across 92,160 positional edits. Computes the edited attention output exactly and uses a baseline gradient for downstream margin prediction.", assumption: "Local exactness applies at the edited attention output. Downstream approximation is tested by execution.", endpoint: "Answer-margin prediction for positional and key/value interventions.", open: "Fixed-donor state-rounding effects on low-bit recurrent-state allocation.", contradicts: ""}
```
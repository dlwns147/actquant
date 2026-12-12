Both questions have **strong potential value**, but both proposed WIN rules admit explanations that would invalidate the allocation decision. I would reject both for repair. Neither is settled by an existing parent.

The named `process/frontier.md`, E-0108 unit-level results and paired outcome records are missing in the packet. I used the available charter, experiment records and published comparisons. Neither rejection depends on a projected precision failure.

## K1 — Timing of recurrent-state compression

**REJECT · strong · strawman-rival**

The temporal allocation question is genuinely open. [StateTier, Table 1 and Appendix A](https://arxiv.org/pdf/2612.07603) establishes an important distinction on Qwen3.5-9B MATH-500. BF16 running state costs 11.1 points, while FP32 running state with INT8 resting checkpoints costs 0.6 points. It does not establish when repeated rounding becomes harmful during generation.

Internally, E-0070 found persistent damage after releasing a layer-0 perturbation, while E-0082 found negligible KV-removable damage at GGA widths. Neither tested the proposed schedule. E-0108 is still indexed as running, and its cited 19-point difference changes both KV and state precision.

**The decisive problem is that a constant hazard can satisfy the proposed drift WIN.** Consider eligible items with A0 length 12,000, so the proposed proportional prediction is 0.50. Suppose the actual unperturbed W4/KV3 continuations would finish after 6,500 tokens. Let each compressed token independently cause irreversible failure with constant probability \(h\), chosen so that

\[
1-(1-h)^{6500}=0.19.
\]

The resulting expected losses are

| Arm | Loss |
|---|---:|
| Static compressed | 0.190 |
| Compressed first 6,000 tokens | 0.177 |
| Compressed last 500 tokens | 0.016 |
| Sham | 0 |

This gives \(A=0.917\), comfortably above 0.70. Late compression loses less than the required \(0.4\times0.5\times0.19=0.038\). Every WIN clause holds under the constant-hazard rival. The example requires neither accumulating drift nor a time-dependent failure probability. Eligibility on A0 does not guarantee equal exposure on the experimental continuations.

Even with identical lengths, a constant hazard predicts exponential survival, and the aggregate ratio weights items by their losses. The proposed unweighted mean of reference-length shares does not generally equal that prediction.

**The reservation calculation also changes the deployment decision.** The [official Qwen3.5-4B configuration](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json) has eight full-attention layers, four KV heads and head dimension 256. Using the packet’s 3.25 effective KV bits and the published 5.784-bit GGA+PW cost gives the following idealized payloads, before block rounding, prompt tokens, temporary buffers and other engine overhead.

| Configuration at 16,384 tokens | Payload |
|---|---:|
| KV3 + GGA+PW | 118.1 MB |
| KV3 + FP32 | 159.4 MB |
| KV4 + FP32 | 193.0 MB |

The ideal switch binds at approximately **10,189 total cached tokens**, with the generated-token allowance reduced by prompt length. The 6,000-token contrast does not establish the performance of that policy.

The proposed five arms cost 2,400–3,600 generations at the stated eligibility estimate, or 28.8–43.2 million tokens at the assumed mean. There are 120–180 independent item clusters. The claimed ratio SE cannot be verified without the joint item-level loss covariance.

**Repair.** Make the decisive question whether a reservation-derived precision schedule beats the strongest feasible static allocation at the same measured peak, including conversion costs. The published [GGA+PW, Tables 1 and 7](https://arxiv.org/pdf/2610.39931) is a serious comparator, with 69.83 versus 63.67 seven-task macro accuracy against STEP+PW at 5.784 versus 5.790 bits on 4B. Use timing and error persistence as secondary mechanism measurements. A valid loss would retire the proposed temporal exchange over that deployment regime.

## K2 — Recurrent decay as a substitute for state precision

**REJECT · strong · association-as-mechanism**

[Forget Faster, §§3–4 and Appendix B](https://arxiv.org/pdf/2611.40077) already establishes the zero-inference-cost decay edit and substantial shortening, including 11.7–18.6% on held-out MATH-500. Its budget sweep makes generic recovery of capped responses a particularly strong rival.

[HybridQuant, Proposition 1 and §§7.1–7.2](https://arxiv.org/pdf/2611.38968) supplies an upper bound on state-error norm under bounded perturbations. It explicitly finds the bound loose for actual rounding and the layer sensitivity prediction unsuccessful. Halving the half-life does not imply halving teacher-forced excess NLL. E-0074 supports protecting slow heads but tests allocation between heads, leaving the proposed decay intervention open.

**The teacher-forced ratio can improve even when the codec perturbation is unchanged.** For a binary next-token prediction with correct-token logit \(z\), let compression subtract a fixed 0.1 from that logit. Its excess NLL is

\[
D(z)=\log(1+e^{-(z-0.1)})-\log(1+e^{-z}).
\]

If the FP32 model assigns the target probability 0.84 at κ=1 and 0.92 at κ=2, the same codec perturbation gives approximately 0.0167 and 0.0084 nats respectively. The ratio is 0.50. The causal threshold passes despite zero reduction in the logit perturbation. This construction holds on identical teacher-forced tokens.

Generic shortening can separately recover enough compressed-arm caps to satisfy the free-generation noninferiority clause. The joint WIN therefore does not establish that shortening the memory horizon attenuated accumulated quantization error.

**The proposed contest also leaves the actual allocation untested.** If the saved state bytes should fund KV precision, the relevant intervention includes KV4 + GGA+PW + κ2. Under the same idealized 16K accounting, that costs approximately 151.7 MB, fitting below KV3 + FP32 at 159.4 MB. The proposed KV3 + GGA+PW versus KV4 + FP32 contest omits this particularly informative alternative and cannot establish the recommended reallocation.

The proposed generation stage costs 960–1,440 continuations before RULER, approximately 11.5–17.3 million generated tokens at 12K apiece. Step 1 adds 2.16–3.60 million teacher-forced token evaluations across four arms. Its independent units are 60 traces. Neither the ratio covariance nor the generation discordance needed to establish a five-point noninferiority margin is available. The four-trace historical interval cannot establish either quantity.

**Repair.** Test whether decay editing changes the best feasible allocation at a common measured cap, allowing the same edit on competing allocations. Measure the paired codec-by-decay interaction on accuracy and completion. If retaining the half-life claim, separately measure propagation of controlled, equal initial state perturbations with matched recurrence inputs. A valid loss would retire decay editing as a way to change the preferred allocation in that regime. It would not refute a mathematical upper bound.

```gate
gate:
- id: "K1"
  verdict: REJECT
  class: strong
  pattern: "strawman-rival"
  parent: ""
  missing: ""
  searched: "Reused 2026-12-10 'hybrid reasoning state reset or swap during chain-of-thought, KV vs state, termination' and 2026-12-13 batch 'site:arxiv.org GDN delayed state quantization active state switch full precision low precision decode midway StateTier Qwen3.5' and 'time-varying precision schedule recurrent state KV cache hybrid linear attention decode length adaptive bits'. Live 2026-12-13 'after:2026-12-12 Gated DeltaNet running state quantization precision handoff delayed writeback hybrid decode'. Checked StateTier, HybridQuant, GGA+PW and official 4B architecture. Grepped internal history, index, claims, outcomes and graveyard for schedule, switch, release, state precision and named experiments."
  nearest: "arXiv:2612.07603 Table 1 and Appendix A; arXiv:2610.39931 Tables 1 and 7; arXiv:2611.38968 §4.2 and §7.1. C-0154 parked, E-0070 audited hold, E-0082 feasibility done with allocation route closed, E-0100 audited hold, E-0108 indexed running."
  shown: "StateTier 9B MATH-500 BF16 running -11.1 points versus exact running and INT8 resting -0.6. GGA+PW 4B beats STEP+PW 69.83 to 63.67 at 5.784 versus 5.790 bits. Internal released layer-0 error can persist through KV, but the removable tail is negligible at GGA widths. No parent compared the proposed schedules on long generation."
  open: "Whether a reservation-derived FP32-to-GGA+PW policy improves paired long-generation accuracy over the best static hybrid allocation at equal measured peak."
  reason: "Constant hazard satisfies WIN. With A0 length 12000 and actual untreated continuation length 6500, choose h so 1-(1-h)^6500=.19. Early and late losses are .177 and .016, A=.917, sham zero. Every drift WIN clause passes. Reference exposure and unweighted mean shares do not identify the rival. The proposed 6000-token intervention also differs from the derived roughly 10189-total-token binding point. E-0108 unit rows and frontier.md missing in packet. No precision rejection."
  contribution: "A successful policy would establish that hybrid servers can exchange growing KV occupancy for running-state precision during generation, while a matched-cost loss would retire that exchange for the tested reservation regime."
  repair: "Make the actual reservation-derived schedule versus the strongest feasible static allocation at equal measured peak decisive. Include packed conversion and queue costs. For causal attribution separately distinguish accumulated damage from constant exposure hazard using comparable exposure and explicitly modeled survival."
  accept_if: "Re-gate when the deployable schedule and static comparator share a measured cap and the decision cannot be triggered solely by unequal exposure."
- id: "K2"
  verdict: REJECT
  class: strong
  pattern: "association-as-mechanism"
  parent: ""
  missing: ""
  searched: "Reused 2026-12-10 'Forget Faster, Think Shorter recurrent memory hybrid' and 2026-12-13 batch 'recurrent decay rescaling quantized state error bound Gated DeltaNet half-life quantization noise forgetting gate adjustment'. Live 2026-12-13 'after:2026-12-12 Qwen3.5 recurrent state quantization forget gate rescaling decay low-bit half life'. Checked Forget Faster method and budget appendix, HybridQuant Proposition 1 and §§7.1–7.2, GGA+PW and official 4B architecture. Grepped internal history, index, claims, outcomes and graveyard for decay, time constant, half-life, slow-head protection and named experiments."
  nearest: "arXiv:2611.40077 §§3–4 and Appendix B; arXiv:2611.38968 §4.2 Proposition 1 and §§7.1–7.2; arXiv:2610.39931 Tables 1 and 7. C-0157 parked, E-0074 feasibility done, C-0158 parked, E-0075 feasibility done, E-0096 audited hold, E-0100 audited hold, E-0107 shelved, E-0108 indexed running."
  shown: "Global decay editing already shortens held-out MATH-500 thinking 11.7–18.6% at unchanged inference cost. The state-error bound is loose under rounding and fails to rank layer sensitivity. E-0074 slow-head protection beats fast-head protection but loses to GGA+PW. None tests decay editing crossed with running-state compression at matched peak."
  open: "Whether a shared decay intervention changes the winning KV/state allocation under a fixed measured runtime cap and whether controlled state-error propagation accounts for that change."
  reason: "The identical -0.1 correct-logit perturbation at FP32 target probabilities .84 and .92 yields excess NLL .0167 and .0084, ratio .50, with unchanged codec perturbation. Generic shortening can simultaneously recover capped responses. Both WIN clauses can therefore hold without the claimed attenuation. The proposed arms omit KV4+GGA+PW+κ2 at approximately 151.7 MB versus KV3+FP32 at 159.4 MB ideal payload, so the claimed reallocation is untested. Frontier and paired unit records missing in packet. No precision rejection."
  contribution: "A demonstrated change in the matched-memory optimum would make recurrent decay part of hybrid precision allocation, while a valid loss would retire the proposed substitution for the tested model, codec and budget."
  repair: "Compare the strongest feasible allocations at one measured cap with the decay intervention available to each, explicitly including the proposed KV upgrade. Decide on paired generation outcomes. For the half-life explanation use controlled equal perturbations and matched recurrence inputs to distinguish propagation from changes in the reference predictive distribution."
  accept_if: "Re-gate when the allocation decision is directly tested at matched cost and the causal claim either has a discriminating propagation test or is secondary to the method contest."
```
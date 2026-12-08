# Preregistration — Answer-direction error at matched decision positions

**In plain words.** Compression can move a hidden state substantially while changing little about which answer token wins. Measure how much error lies along directions separating the gold token from plausible competitors, and compare that ordering with total error. [INFER]

- Type: discriminative
- Target claims: C-0039 (smaller answer-direction error despite larger total error).
- Depends on: none
- Question: Does the knapsack have lower answer-direction error and higher orthogonal error than `s0le` at both targets?

## Machine-readable predictions

```predictions
- claim: C-0039
  metric: target_budgets_with_lower_projected_and_higher_orthogonal_energy
  group: knapsack_vs_s0le
  direction: above
  threshold: 1
  why: "The predicted separation of error directions must occur at both target budgets."
```

## Hypotheses under test and predictions

| Hypothesis | Predicted observation | Competing observation |
|---|---|---|
| Error direction explains the target ordering. | The knapsack has lower projected energy despite higher orthogonal and total error at both targets. | The knapsack has higher projected energy at either target, or projected and total energy rank the arms alike. |
| Shuffle stability also tracks decisions. | Where the diagnostics disagree, stability can favor the more accurate arm. | Lower projected error can favor the more accurate arm even when it is less stable. Neither comparison requires exclusivity. |

## Design

- Manipulated variable: Compare total error with its projection under a common decision prefix. Keep prefixes, orders, competitor tokens and reference identical across compressed arms. The simple baseline is total squared error. [INFER]
- Model and data: Use intact Qwen3-8B configurations at the two targets and two controls, with one shared FP16 reference. Freeze a common benchmark-free manifest for both GPU probes, including synthetic classification with shuffled demonstrations and retrieval with shuffled unique-key records. Require unambiguous single-token answers. Start with 32 prompts and two counterbalanced orders. If timing permits, extend to approximately 200 prompts and four orders using the frozen manifest. The extension depends only on throughput. [INFER]
- Seeds: Freeze three generator seeds and distribute the prompt total across them. The independent sampling unit is the base prompt. [INFER]
- Measurement: At the matched answer position, select FP16’s five highest-scoring non-gold competitors. Form the span of their gold-minus-competitor output-weight vectors. Project the compressed-minus-FP16 post-normalization hidden state onto that span. Average energies over orders before comparing arms. [INFER]
- Known answers: FP16 against itself must give zero. Nonzero noise planted inside the span must retain its full energy under projection. Isotropic noise must yield a mean projected fraction consistent with measured rank divided by hidden dimension. [INFER]

## Metrics

Report projected, orthogonal and total squared energy by budget, family and arm. For the shared comparison, count base prompts where lower projected error and higher shuffle agreement favor opposite arms. Compare their fractions of correct orders, retain ties, and report a paired interval across base prompts. A prompt answered correctly on one of two orders receives correctness 0.5. [INFER]

## Decision rule

| Outcome | Interpretation and next stage after audit |
|---|---|
| Both targets show the predicted separation from total error. | Retain the hypothesis for independent prospective replication on a fresh verdict. Historical alignment alone cannot validate a search metric. |
| Projected error is worse at either target or ranks the arms like total error there. | Record the registered counterevidence for C-0039. Control-budget signs cannot trigger its falsifier. |
| Signs or discordant-prompt correctness are unresolved, or fixtures fail. | Report the estimates, ties and uncertainty. Leave comparative explanatory power open. |

## Budget

- Max GPU-hours: 8 on L40S hardware, including a one-prompt memory and timing test. The source estimates of 2–4 GPU-hours for a pilot and 4–8 for a larger shared run are unmeasured. Reuse identical forward outputs across probes where available. [INFER]
- Max wall-clock: 8 hours on one GPU. Report the completed panel if the cap binds. [INFER]

## Pseudocode

```
freeze prompts, orders, seeds and reference competitor sets
smoke-test projection, throughput and memory
measure projected, orthogonal and total energy on matched prefixes
compare target orderings and summarize uncertainty over base prompts
join discordant prompt results when stability outputs are available
```

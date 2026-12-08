## Review of the draft for C-0115 (passage-order metric)

**Summary.** The draft proposes a paired "are these two passages in the original order?" test. It uses both orders and both yes/no label maps. It scores the sign of the order-dependent evidence and compares the resulting ranking with J on the five-config panel at 5.155 and 5.762 GiB. The bias-cancelling construction is clean and costs little. I still have three major problems. The ID it registers collides with an existing claim. The test cannot return a win or a kill at 5 configs. The metric also does not exercise the failure mechanism the project has observed. My confidence is moderate. I did not run the idea, and this is a review only.

**Novelty.** I ran one independent search under different terminology. Query: quantization, order or shuffle sensitivity, long-context compression, benchmark-free. It found order-sensitivity papers (arXiv:2601.14152, arXiv:2502.04134) and a quantized long-context evaluation (arXiv:2602.04099). None uses a passage-order decision to rank mixed-precision allocations. The draft's two cited papers on order prediction or coherence are consistent with what I found. I found no published match, so I don't raise a novelty fatal. The significance issue is under I2.

**I1 (major): ID collision and unmet nearest-attempt rule.**
- The draft registers a new claim as `C-0118`. That ID already exists in the ledger as "Splices make up 9% of lookup failures". The next free ID is C-0120.
- The draft calls G-0082 (crossed-context assignment M) "not revived". G-0082 scored whether a continuation fits its own context versus a crossed one. Its design gate on FP16 was .797 and its equal-budget concordance was .462 against J's .561. It also showed quantized models scoring above FP16 while own-span log-probability deteriorated.
- Passage order is the same contrast read through a binary question. The project directive requires naming the nearest attempt and the observation on which the prediction differs. The draft only argues the readout differs.
- Counter-proposal:
  - Re-register as C-0120.
  - Add a FP16 reference column in the same run: M for FP16 and, per config, whether M exceeds FP16.
  - Make "any quantized config's M exceeds FP16's M by more than the document-bootstrap interval" an explicit kill row. That is exactly G-0082's failure signature, and it costs nothing extra.

**I2 (major): the screen cannot return PROMOTE or KILL, and it does not touch the observed failure mechanism.**
- *Decidability.*
  - There are 10 pairs per budget, and one extra correct pair is 0.10. The win row also requires a positive simultaneous lower bound on the gain. With only five models, a bootstrap bound at that scale can hardly exclude zero.
  - The kill row requires an upper bound below zero, which is equally unlikely.
  - The draft's own Size note says it "can return HOLD for a one-pair difference". I expect it to return HOLD in most outcomes, so the next action would not change.
- *Mechanism.*
  - The test uses short UltraChat paragraph pairs, which are a few hundred tokens. At that length the KV-cache and pruning axes are barely exercised.
  - The project's failures are 16K-context output events. Examples are json_kv multi-token copy corruption after a correct prefix, and qasper bare "unanswerable".
  - A sign-only score may also saturate near 1.0 on an 8B model.
- Counter-proposal, which replaces the 5-config concordance design and is cheaper per decision:
  1. Score all 40 panel configs (they already have archs and stored verdicts). Use within-budget pairs pooled across budgets. The panel is over-used, but that is acceptable for a rejection screen.
  2. Cut documents from 256 to 128 to pay for the extra configs.
  3. Add a long-context arm. Use two roughly 4–6K-token halves of non-verdict documents, so the KV and pruning paths are actually exercised. Do not use the gov_report J corpus.
  4. Run a saturation pre-check on FP16 and 3 configs at 32 documents. If the sign-only M is above 0.97 or below 0.55 for FP16, stop before the full run. The task is then unreadable.
  5. Make the primary readout concordance (a Kendall-tau-style statistic) over all within-budget pairs. Take the kill row from its clustered bootstrap upper bound, and keep the existing win and kill thresholds' structure.

**I3 (major, the most consequential for the next action): no theory links sign-preservation to the benchmark failure.**
- The draft says transfer is "speculative". The charter requires a metric derived from how quantization error reaches decisions. The cancellation of a constant offset is algebra, not that derivation.
- Counter-proposal: state a falsifiable bridge in the prereg and check it in the same run.
  - Prediction: where a config's M falls, the loss concentrates in tasks that need cross-passage ordering or span copying (json_kv, qasper), not in classification (TREC, Banking77).
  - Check: the secondary per-task correlation of M with each task's score across the 40 configs.
  - If M tracks only classification or nothing, treat it as the "too narrow" rival (the draft's rival 3) and kill.
  - This adds no GPU cost, since verdicts are stored.

**Minor.**
- The 8-GPU-hour cap is sized for 10 configs. Re-project it after the smoke run for 40 configs of short prompts, or for the long-context arm.
- The draft says the J concordance counts (7/10 and 5/10) come from the archive. It then recomputes on the common-item intersection. Keep that recomputation and report the difference, as the draft says.

```verdict
pass: false
rank: [C-0120-passage-order-40config-with-FP16-and-long-context-arm]
issues:
  - id: I1
    issue: "The draft registers its claim as C-0118, but C-0118 already exists in the ledger (observation: splices make up 9% of lookup failures; next free ID is C-0120). It also asserts that the nearest graveyard item, G-0082 (crossed-context assignment M: equal-budget concordance .462 vs J .561, quantized configs scoring above FP16), is not revived, without naming an observation on which the new prediction differs."
    counter_proposal: "Register the claim as C-0120. Add FP16 and per-config M relative to FP16 in the same run, and add a kill row: any quantized config whose M exceeds FP16 by more than the document-bootstrap interval is the G-0082 failure signature and refutes the metric."
    severity: major
    changes: "A quantized-above-FP16 result kills the claim on its own (and states the revive_if check); otherwise the claim keeps a valid ledger ID and an explicit nearest-attempt differentiation."
    replaces: "The unargued 'neither failed objective is being revived' paragraph and the claim id C-0118."
  - id: I2
    issue: "With five configs and ten pairs per budget, one pair is 0.10 and the win row also demands a positive simultaneous bootstrap lower bound, so the screen will almost always return HOLD and the next action does not change. The short UltraChat paragraph pairs barely exercise KV and pruning, while the observed failures are 16K-context copy corruption and bare unanswerable outputs. A sign-only score may also saturate."
    counter_proposal: "Score all 40 stored panel configs with within-budget pairs pooled across budgets (concordance as a Kendall-tau-style statistic, clustered bootstrap), reduce to 128 documents, add a long-context arm (two non-verdict halves of about 4-6K tokens each, not the gov_report corpus), and run a 32-document saturation check on FP16 and 3 configs first, stopping if sign-only M is above 0.97 or below 0.55 for FP16."
    severity: major
    changes: "Turns an almost-certain HOLD into a decisive PROMOTE or KILL at both budgets, and stops the run early if the task is unreadable at FP16."
    replaces: "The five-arm, ten-pair concordance primary, the 256-document manifest, and the short-passage-only calibration."
  - id: I3
    issue: "The bridge from order-sign preservation to the benchmark decisions is only 'speculative'; the charter requires a metric derived from how error reaches scored decisions, and the draft's constant-offset cancellation is algebra, not that derivation."
    counter_proposal: "Preregister a bridge prediction checked on stored verdicts at no GPU cost: M should track the tasks that need cross-passage ordering or span copying (json_kv, qasper) across the 40 configs, not classification tasks (TREC, Banking77). If M tracks only classification or none, mark the narrow-skill rival as holding and kill."
    severity: major
    changes: "Distinguishes a transferable metric from a narrow discourse skill, which the five-config concordance cannot do."
    replaces: "The unresolved 'narrow skill' rival being left as an unmeasured speculation."
endorse: []
```

```searches-jsonl
{"query":"benchmark-free evaluation of quantized LLM shuffled context order sensitivity long-context compression ranking arXiv","where":"web","purpose":"Independent novelty check for using a passage-order decision as a benchmark-free metric to rank compressed or quantized allocations, under neighbouring terminology (order sensitivity, shuffled context, quantized long-context evaluation).","found":[{"id":"arXiv:2601.14152","title":"Lost in the Prompt Order","relevance":"partial","note":"Order sensitivity in multiple-choice prompts attributed to causal attention; no quantization or compression ranking."},{"id":"arXiv:2502.04134","title":"The Order Effect: Investigating Prompt Sensitivity to Input Order in LLMs","relevance":"partial","note":"Input-order sensitivity of LLM outputs; no compression-allocation ranking."},{"id":"arXiv:2602.04099","title":"unverified title (arXiv:2602.04099, long-context benchmark framework with quantized variants as robustness checks)","relevance":"partial","note":"Reported only through a search summary; title not read, so treat as unverified recollection."}],"conclusion":"No located work uses a paired passage-order decision to rank mixed-precision allocations; no novelty fatal. The significance and decidability concerns stand independently."}
```
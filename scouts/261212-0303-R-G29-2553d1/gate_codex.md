**K1 — REJECT as submitted. Class: strong.** At any fixed continuation prefix, every generated token is younger than every prompt token. The proposed patch therefore changes source and age together. A model that reads progressively less from older positions, with no special reliance on its own conclusions, can satisfy all three WIN conditions. Protecting the younger part of the cache can improve accuracy and reduce caps. Items with an early correct answer can account for two thirds of the recovered caps simply because they account for two thirds of the recoverable cases. On the same prefixes, restoring generated tokens can beat restoring still older prompt tokens under that same age-only account.

The deployment question survives. PM-KVQ lowers a block’s precision as its memory fills and assigns final widths by block sensitivity. E-0080 showed that the **internal** progressive schedule reached static KV2 on long inputs. Extending that result to the official allocator would discard part of the frontier comparator. BreadthKV explicitly distinguishes prompt from decode tokens, but its method says, “The prompt is kept in full and not counted, for every method.” That leaves open the decision K1 could change: whether to spend scarce bytes on the generated trace when the long prompt must come out of the same budget. [PM-KVQ §§3.1–3.4](https://arxiv.org/html/2505.18610v2#S3) · [BreadthKV §3](https://arxiv.org/html/2610.05685v1#S3)

The budget also depends on the workload. Before the shared high-precision window and metadata, a 2-bit prompt of length \(P\) and a 4-bit trace of length \(G\) average \(2+2G/(P+G)\) bits. A 2.5-bit target requires \(P=3G\). A 16K prompt with a 32K trace averages **3.33 bits**. Matching both policies at that measured peak would answer a legitimate question at a different budget. At the proposed 20% paired discordance, 400 items give a 95% half-width of about **4.4 points**. An observed four-point gain alone would miss the positive-lower-bound rule, even if all 400 items qualified.

```gate
gate:
  - id: "K1"
    verdict: REJECT
    class: strong
    pattern: "strawman-rival"
    parent: ""
    missing: ""
    searched: >-
      Reused 2026-12-12 searches “KV cache quantization reasoning prompt tokens versus generated thinking tokens precision allocation long input long output 2026”
      and “repetition loop onset attention to own generated tokens self-attention fidelity reasoning model loop mechanism 2026 arXiv.”
      Live 2026-12-12 alias search covered asymmetric prefill/decode KV storage and different bit widths for prompt versus generated tokens. Checked the PM-KVQ method and official release and BreadthKV’s prompt accounting.
    nearest: >-
      arXiv:2505.18610v2 §§3.1–3.4, Fig. 1; arXiv:2610.05685v1 §3, Fig. 1.
      C-0159 parked, E-0078 exploratory: progressive versus static KV2 on hard MATH, with written trajectory versus cache history as the carrier question.
      E-0080 done, peak audit outstanding. E-0096 audited HOLD. E-0097/C-0163 audited KILL, G-0171. E-0098 running.
    shown: >-
      E-0096 located losses in unfinished thinking. E-0097 tested long-trace versus short-calibration scores inside a layer allocator:
      0.0 points [-3.75,+3.75], with 29 capped-to-correct swaps against 28 in reverse.
      G-0171 requires a termination-predictive score or a tier that separates those allocations to revive that claim.
      K1 proposes a distinct intervention. Neither internal comparison tested lifetime precision by token source.
      BreadthKV already shows that changing the precision/count trade can reduce caps while exempting prompt bytes from its budget.
    open: >-
      Does prompt-2/trace-4 improve paired accuracy and cap rate over full PM-KVQ at the same measured batch-16 peak on prompt-dependent long-input, long-output items?
      Separately, at comparable age and restoration cost, does reading a cached earlier conclusion increase correct closure more than reading other old trace content?
    reason: >-
      A source-blind age effect can satisfy the entire WIN rule. Generated rows are always younger than prompt rows on the patched prefix,
      and the early-answer share of recovered caps has no adjustment for how many caps were recoverable in that stratum.
      Equal bytes also leave the two patches free to remove different amounts of quantization error. These ambiguities follow from the contrasts themselves.
    contribution: >-
      A matched-peak win would justify reserving lifetime precision for generated tokens on this workload.
      A decisive loss would rule out that reservation at the tested budget. It would leave the cause of unfinished thinking and the ranking of static allocators open.
    repair: >-
      Make the deployment decision turn on paired accuracy against full PM-KVQ and the strongest feasible fixed-W4 baseline at a common measured peak,
      with the prompt, decode cap, buffers and metadata charged to every arm. Establish which eligible length pairs actually fit that peak.
      For the causal claim, use fixed prefixes containing a verified earlier conclusion and compare restoring its KV rows with restoring equally old,
      equally sized non-conclusion spans across matched prefixes, controlling the removed error. Score correct closure within the same continuation horizon.
      Keep that causal result secondary to the allocation decision.
```
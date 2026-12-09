```gaps
gaps:
  - title: "Does a degraded KV cache make a model fall back to the particular answer stored in its weights?"
    root_question: "When the passage and the model’s prior disagree, does cache compression shift a generated answer toward that model’s own closed-book answer often enough to guide joint W/KV allocation for RAG?"
    contribution: "If the hypothesis wins, two allocations can give the same correct answer on an ordinary RAG item while relying on different sources. Allocation researchers could use controlled evidence substitutions to identify which pick will still follow a corrected passage."
    source_type: "bridge (our observation x a paper's account)"
    source: >
      ACL:2026.groundlm-1.38, abstract: over 90% of judged faithfulness flips under INT4 offline KV were negative, including losses among factually correct answers. Removing this result removes the published cache failure the question seeks to explain.
      DOI:10.1007/s10791-026-10580-5, Qwen2.5-7B precision sweep: closed-book accuracy fell from 1.00 to 0.88 while following a conflicting passage held up. Removing this result removes the reason to use a change in weight precision to identify which prior answer the cache could expose.
      ACL:2026.groundlm-1.16, abstract: under weight quantization, lost faithful answers went off target without an increase in original-answer frequency. Removing it would replace an empirically supported rival with a generic noise model.
      E-0022, KILT line: independent band draws hit the generation cap 7.6–22 times per 100 outputs. Removing it would omit a material competing destination for failed generations from the scorer.
      E-0062, within-cap line: only 10–37% of allocation pairs were separable on 100 items. Removing it would allow a small diagnostic panel to double as evidence for a ranking it cannot resolve.
    first_pass: >
      The stage-one source-switch question survives, but repeating a familiar answer is insufficient evidence. Stage two adds a termination rival. The revised test also uses questions for which two weight plans actually produce different closed-book answers: this gives each plan a distinct, falsifiable prediction on the identical passage.
    thesis: "T-1, a within-budget score for each dense-Transformer RAG benchmark."
    hypothesis: >
      A coarser cache weakens the influence of supplied evidence while leaving a weight-dependent answer available. For a question where weight plans A and B independently answer a and b, coarse KV should selectively increase a under A and b under B, even though neither answer appears in the passage. The predicted paired interaction D is positive.
    rival: >
      Compression causes generic loss of answerability, selection of an in-context distractor, or failure to terminate. All three mechanisms can reduce correct answers under both weight plans. None alone predicts that the identity of the extra wrong answer tracks the switch from a to b, so they predict D near zero on the same free generations.
    estimand: >
      For each weight plan, score a generation +1 if it gives that plan’s closed-book answer, −1 if it gives the other plan’s answer, and 0 otherwise. D is the mean coarse-minus-fine KV change in this score, averaged equally over the two plans and two substituted passages, then over eligible questions. Its unit is net own-prior returns per question. Eligibility is fixed before observing any cache-arm outputs.
    poc: >
      Screen independent, non-verdict factual questions by cheap closed-book generation under two predeclared AWQ plans. Target 128 distinct questions with different, unambiguous short answers under the two plans. Confirm both answers on a held-out paraphrase and exclude aliases of the same entity. Report the screened denominator and eligible fraction. At 16K on Qwen3-8B, rebuild each document with one of two plausible, token-length-matched substitute answers, replacing every support span and excluding both closed-book answers and their aliases. Cross both W plans with the same fine and coarse KV plans, holding ThinK fixed. Only the byte-matched diagonal is eligible for a deployment comparison. Generate all eight replies per question with the same decoder, cap and GPU type. Score the first complete answer using frozen alias rules. Count an unresolved cap hit as zero and retain it as a distinct failure category, alongside distractor answers and other outputs. Preserve tokens and answer-position logits. At 128 questions, a question-level SD of 0.50 would give an approximate 95% half-width of 0.087 for D. Estimate the actual interval by paired question bootstrap. The long passes total 1,024 prefills, or 16.8M input tokens. At a measured end-to-end rate equivalent to 100–200 input tokens/s, those passes would take 23–47 A100 GPU-hours. Allow up to 8 further hours for screening and smoke tests. Verify throughput and eligibility yield before committing the full panel.
    win_kill: >
      A lower 95% bound above zero supports selective fallback. An upper bound at or below zero rejects the directional prediction. An interval crossing zero leaves the mechanism unresolved. Even a positive D on these deliberately informative questions earns no allocation claim by itself. Its measured prevalence in the unscreened population determines how much of ordinary RAG behavior it could explain. Advance the substitution score only to a separate prospective trial: rank fresh intact allocations by the fraction of calibration questions on which the answer follows both substitutions, and compare against direct calibration QA accuracy at equal GPU time. Lock both picks before scoring fresh KILT questions. Report paired per-task results within each target cap against the direct-score pick, grid and unchanged knapsack. If the substitution score fails to improve selection, retain the diagnosis and retire the score.
```

```searches
searches:
  - query: "KV cache quantization counterfactual passage parametric answer context memory conflict RAG quantized cache weight quantization prior answer substitution same questions KV eviction COMPKC"
    where: "Web search, with arXiv primary record checked"
    hits: ["arXiv:2611.06397 Where Should a KV-Cache Repair Budget Go? Distractor Structure and Contextual Compatibility in Non-Prefix Reuse"]
    open: "A damaged cache can redirect an answer to a similar passage. That finding motivates explicitly scoring distractor answers. It does not establish a return to a weight-plan-specific answer absent from the context."
  - query: "KILT RAG quantized LLM truncation max tokens closed book prior answer EM alias distractor answer counterfactual cache quantization"
    where: "Web search"
    hits: []
    open: "No additional primary result verified from this search."
refs:
  - {id: "arXiv:2611.06397", title: "Where Should a KV-Cache Repair Budget Go? Distractor Structure and Contextual Compatibility in Non-Prefix Reuse", url: "https://arxiv.org/abs/2611.06397", checked: "2026-12-09"}
papers:
  - id: "arXiv:2611.06397"
    title: "Where Should a KV-Cache Repair Budget Go? Distractor Structure and Contextual Compatibility in Non-Prefix Reuse"
    date: "2026-11"
    result: "Across three 7B–8B models and four datasets, non-prefix cache reuse lost 19–100% of context-dependent questions answered by full prefill. Recomputing a retrieved chunk after moving it next to the question beat InfoFlow-style reordering in six of nine tested settings at a 5% repair budget."
    assumption: "Independently prefetched passages can become contextually incompatible when reused together."
    endpoint: "Generated-answer correctness on questions requiring supplied context, under controlled changes to the surrounding passages."
    open: "Reuse changes the context in which cached representations were written. The study leaves open which answer a low-bit cache favors when evidence and closed-book recall disagree."
    contradicts: ""
```

**Unverified:** The observation sheet gives KILT cap-hit rates but no item-level evidence of fallback to closed-book answers. The eligible-question count, paired variance, equal-byte plan pair and end-to-end throughput are design assumptions. The 64 GPU-hour feasibility estimate depends on the initial screen and smoke measurement.
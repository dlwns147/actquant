```gaps
gaps:
  - title: "Can a compressed model recover document evidence on questions it declines to answer?"
    root_question: "When equal-memory configurations diverge on document QA, can the configuration that abstains still generate the correct answer when the document’s evidence is changed under a fixed prompt?"
    contribution: "If the hypothesis wins, a compressed model can retain the ability to use document evidence across a native abstention decision. Evaluators would have a reason to measure that decision separately when ranking configurations for Qasper."
    source_type: "bridge (our observation x a paper's account)"
    source: >-
      observations.md line 33 supplies the same-model, same-budget discrepancy: at 4.548 GiB the arm with 60 bare abstentions in 178 prompts trailed the arm with four by 10 Qasper points. Removing this line removes the link to allocation choice. ACL:2026.emnlp-main.549 §4.1 shows that an uncertainty cue can elicit abstention on previously solved questions. Removing it would make re-prompting look like an adequate intervention, although it changes the behavior being explained. ACL:2024.findings-emnlp.197 §5 shows that context perturbations themselves alter Qasper abstention and task scores. Removing it would omit the evidence-access rival and its essential control: both document versions must remain equally answerable.
    first_pass: >-
      Stage-one entry 2 survives in narrower form. The archive gives marginal refusal counts, with no gold-answerability breakdown. It cannot identify 56 false refusals. I dropped the proposed exchange of gates between configurations: one configuration can answer an item that another cannot solve, so swapping their decisions can change F1 under either mechanism.
    thesis: "T-1, benchmark-faithful scoring of Transformer W/KV/pruning configurations."
    hypothesis: >-
      Compression can favor the learned abstention response while leaving enough document information for correct generation. On answerable document pairs where one allocation refuses both versions and a second answers both correctly, blocking the first allocation’s refusal opening will recover both assigned answers on more than half of pairs. This is a prediction about recoverable behavior under a specified intervention, not a claim that the model had already computed the answer before decoding.
    rival: >-
      The abstaining allocation has lost access to the relation that distinguishes the two answers. Blocking its refusal can elicit plausible text, including a value copied from the document. It predicts recovery of both correctly assigned values on at most half of eligible pairs. Without sensitivity to the assignment, any fixed answer fails on at least one version.
    estimand: "The proportion of eligible independent document pairs for which the natively abstaining allocation generates the correct answer in both counterfactual versions after its refusal opening is blocked."
    poc: >-
      Predeclare two fresh knapsack-independent, equal-byte Qwen3-8B allocations at 4.548 GiB. Use 256 independently authored or sampled 16K scientific-document templates, one question per template. Each version contains both candidate values. Exchange which entity has which value, counterbalance mention order, and keep the question, answerability, prompt and token budget fixed. Run native greedy decoding on both versions with both allocations. A template is eligible if exactly one allocation emits bare “unanswerable” twice and the other generates both correct values. For the refusing arm, reuse its prefill, mask only the opening token of its observed refusal at the first content decision, and resume ordinary greedy decoding. Choose answers with distinct opening tokens from the refusal. Count only normalized full-answer matches on both versions. Apply the same mask to the correctly answering arm as a scorer and decoding control. All 256 templates enter eligibility screening; the eligible count is unknown. At 60 eligible independent templates the worst-case 95% Wilson half-width is about 12 percentage points, and at 30 it is about 17. The native screen costs 1,024 prefills, or 16.8M input tokens. At an assumed effective 150–300 prefill tokens/s that is 16–31 GPU-hours; allowing for decoding and controls gives a planning estimate of 20–45 A100 GPU-hours. Verify throughput on the required one-item smoke run before committing to the panel.
    win_kill: >-
      A 95% lower bound above 0.50 establishes recovery on a majority of the paired refusals. The next selection trial would compare a cheap score of native answer/abstain decisions on independent answerable and unanswerable task-format inputs against a trained answerability probe and direct complete-item anchor scoring. Match total GPU time including fitting, lock rankings before fresh Qasper evaluation, and judge by within-budget Kendall τ-b against native Qasper F1. Compare locked picks with unchanged grid and knapsack at matched bytes. An upper bound below 0.50 kills the majority-recovery claim for this intervention and favors scoring generated answers. An interval spanning 0.50, too few discordant templates, or a failed decoding control leaves the mechanism unresolved. The majority threshold determines whether a gate-focused metric is worth testing; it is neither a fitted cutoff nor a claim about the fraction of the historical 10-point gap explained.
```

**Stage-one entry 1 drops out.** At 5.762 GiB, both arms had first-token top-1 of 1.000 despite 38 versus five exclusive correct items, and label renaming mostly preserved the erroneous class. That identifies class identity as the endpoint. It does not distinguish retrieval of an individual demonstration from classification using a class representation. The proposed donor-label exchange changes both the donor’s label and the examples used to construct each class vector. Both accounts can therefore predict the same switch on the same query. A better rank correlation for one probe would select a predictor while leaving the proposed mechanism unresolved. [Observation, line 35](stage2/observations.md:35) · [C3V, Algorithm 1](https://aclanthology.org/2026.findings-acl.1527.pdf)

**Unverified evidence.** The stage-two record gives neither the item-level overlap and gold labels behind the 60 versus four abstentions nor an audit status for that archive row. It also gives no refusal rate for fresh knapsack-independent allocations. The historical counts cannot supply an eligible sample size or guarantee the proposed precision. [Observation, line 33](stage2/observations.md:33)

```searches
searches:
  - query: "QASPER over abstention answerable forced answering abstention scientific document QA Wen Oracle evidence rescue correct answer language model refusal override question answering hidden answer span document context"
    where: "Web search, authors’ paper and ACL Anthology"
    hits: ["ACL:2024.findings-emnlp.197 Characterizing LLM Abstention Behavior in Science QA with Context Perturbations"]
    open: "Changing the supplied context can change both abstention and score. The paper does not test recovery under an answer-preserving evidence exchange at fixed compression."
  - query: "site:aclanthology.org Characterizing LLM Abstention Behavior in Science QA with Context Wen"
    where: "ACL Anthology, article and PDF"
    hits: ["ACL:2024.findings-emnlp.197", "ACL:2026.emnlp-main.549 LLM Abstention Can Be a Prompt Artifact, in Addition to Genuine Uncertainty"]
    open: "The newer paper explains why an altered prompt can produce an apparent rescue. It leaves recoverability under a fixed document-QA prompt and fixed allocation open."
  - query: "LLM over abstention correct answer forced answer document question answering false abstention in context SQuAD answerable would have answered correctly counterfactual evaluation refusal 2026"
    where: "Web search, ACL Anthology and arXiv"
    hits: ["ACL:2026.wmt-main.129", "arXiv:2607.08456"]
    open: "These stage-one sources separate answerability from answering. Neither supplies the item-level counterfactual needed for the allocation comparison."
  - query: "2026 in-context learning nearest neighbor class conditional vectors local label permutation same class label renaming compression ranking TREC model mechanism donor"
    where: "Web search, ACL Anthology, C3V Algorithm 1"
    hits: ["ACL:2026.findings-acl.1527", "ACL:2026.findings-acl.314"]
    open: "Reassigning demonstrations alters the class vectors and local supervision together. The proposed exchange gives no distinct signed prediction."
refs:
  - {id: "ACL:2024.findings-emnlp.197", title: "Characterizing LLM Abstention Behavior in Science QA with Context Perturbations", url: "https://aclanthology.org/2024.findings-emnlp.197/", checked: "2026-12-09"}
  - {id: "ACL:2026.emnlp-main.549", title: "LLM Abstention Can Be a Prompt Artifact, in Addition to Genuine Uncertainty", url: "https://aclanthology.org/2026.emnlp-main.549/", checked: "2026-12-09"}
papers:
  - id: "ACL:2024.findings-emnlp.197"
    title: "Characterizing LLM Abstention Behavior in Science QA with Context Perturbations"
    date: "2024-11"
    result: "Six models on four QA datasets showed context-dependent abstention. In the authors’ Qasper error analysis, they attributed about 50% of GPT-3.5 failures on inspected answerable questions to unresolved anaphora when context was removed."
    assumption: "Perturbing supplied evidence changes what the model can establish from context; the effect depends on the question type."
    endpoint: "Generated-answer task score and abstention behavior under context perturbation, including Qasper."
    open: "Whether a refused answer remains recoverable when both document versions contain sufficient evidence."
    contradicts: ""
  - id: "ACL:2026.emnlp-main.549"
    title: "LLM Abstention Can Be a Prompt Artifact, in Addition to Genuine Uncertainty"
    date: "2026-10"
    result: "In the §4.1 true/false comparison, accuracy fell by 19.8 percentage points on average and abstention reached 34.5% after the uncertainty cue was introduced."
    assumption: "The underlying problem stays solvable across the prompt manipulation."
    endpoint: "Question-level accuracy and abstention rate under changes to the available response format."
    open: "Whether joint compression changes access to supported document answers or the decision to emit them with the original prompt held fixed."
    contradicts: ""
```
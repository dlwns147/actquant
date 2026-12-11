The draft needs revision before it opens a research thread. I reproduced the grid memory overspend at all ten archived budgets, and the completed prose and synthetic probes already show that the hidden-state error reversal is specific to the pooled synthetic comparison. The independent scan found a more direct open question: nearly all of the apparent lookup advantage at the two target budgets comes from cases where one configuration emits the correct value immediately and the other begins with a preamble. The saved outputs end before we can tell whether those answers recover. [OBS:context/codex_rounds/R13_review_by_codex.md] [OBS:STATE.yaml] [OBS:experiment/results/raw]

### I1. Correct the grid baseline before a prospective verdict

For C-0073 (grid memory eligibility), I ran the repository’s memory function on each archived Qwen3-8B grid configuration at 16,384 tokens, with group size 128, residual length 128, and an eight-token attention sink. The grid used **5.179679 and 5.786124 GiB**, exceeding the 5.155 and 5.762 GiB caps by **0.024679 and 0.024124 GiB**, respectively. All ten grid configurations exceeded their archived caps under that formula. E-0010 (the audited byte recount and panel reweighting) covers knapsack and `s0le`, the prose-divergence search pick. Its packed-memory eligibility results depend on the accounting convention. [OBS:/login2-data/leesangjun/SJ/actquant/search/utils/func.py] [OBS:/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2611230600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_grid/archs.csv] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0010/results/full/memory_summary.json]

Record the overspend as an observation under the project formula. For the prospective verdict, apply the exact byte cap to the original grid candidate set, use the original grid selection rule, and freeze the resulting comparator hashes before opening fresh items. This is a baseline correction that can proceed independently of the research threads. [INFER]

### I2. Narrow the fidelity claim using the completed probes

C-0074 (an input-dependent reversal in hidden-state fidelity) uses the wrong execution status. E-0011 (the synthetic decision-subspace test) passed its final audit, and E-0019 (the prose hidden-state probe) already produced results. On 16 held-out prose documents, the reported knapsack-minus-`s0le` total squared hidden-state error was **+116.8** and **+37.9** at the two targets. In the synthetic probe, I recomputed family means from the saved per-prompt values. The difference was **+2,529** and **+29** on 102 classification prompts, and **−4,370** and **−94** on 99 lookup prompts. These are rounded means in squared hidden-state units from one pass per configuration in each probe. The synthetic reversal comes from lookup, and the synthetic readout uses one terminal prompt position while the prose readout averages 512 positions per document. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0011/audit_codex.md] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0011/results/per_prompt.csv] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0019/attempts/attempt-1/exec_report.md]

Record the family-level pattern and defer the proposed length-control run. If the lookup contrast survives complete-answer scoring, compare the same hidden-state quantity at one matched prediction position per input, with common context length, reference and cache execution. KVTuner studies stability of layer sensitivity under key/value cache quantization. MixQuant studies sensitivity to upstream bit widths. Those are adjacent results with different measurements from this joint-allocation comparison. [INFER] [FACT:arXiv:2502.04420] [FACT:arXiv:2607.23047] [KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference](https://arxiv.org/abs/2502.04420) · [MixQuant: Adaptive Mixed-Precision Quantization for Large Language Models](https://arxiv.org/abs/2607.23047)

### I3. Promote the first-token readout question from the independent scan

The draft notices preambles but omits the cheapest direct test of their effect. On 99 lookup prompts with four orders each in E-0012 (the shuffle-agreement probe), a correct first token paired with ` The` accounted for **62 of 63** and **47 of 50** net additional correct first tokens for knapsack at 5.155 and 5.762 GiB, respectively, in one run per configuration. Published multiple-choice results establish a precedent for first-token and complete-text disagreement. The paired effect on complete lookup answers remains open. [OBS:experiment/results/raw] [FACT:arXiv:2402.14499] [“My Answer is C”: First-Token Probabilities Do Not Match Text Answers in Instruction-Tuned Language Models](https://arxiv.org/abs/2402.14499)

Replay the same prompts and orders with the intact configurations. Freeze the response boundary and parser, score the uniquely asserted value, and compare the change in the paired configuration contrast with intervals over base prompts. Retain the generated tokens and the gold-versus-best-alternative value logit gap at the value position. The independent scan’s **0.5–1.5 GPU-hour** estimate is provisional pending a one-prompt continuation timing check. [INFER] [OBS:your_own_scan.md]

### I4. Require identifiable records in any mechanism probe

The independent scan also found that **95 of 99** synthetic lookup prompts repeat the target value under a different key. A complete answer can therefore be scored as correct without identifying the queried record. *Lost in the Middle: How Language Models Use Long Contexts* uses unique keys and values and varies target position. Fold that control into the existing collision and position hypotheses. At 4.548 GiB, query both keys, cross payload exchanges with whole-record position exchanges, and score complete responses with distinguishable payloads. This can distinguish an error that follows the record, slot, or payload. [OBS:experiment/results/manifest.json] [OBS:knowledge/claims.jsonl] [FACT:arXiv:2307.03172] [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)

### I5. Reuse the archived retrieval contribution estimate

For C-0056 (retrieval’s contribution to the target-budget wins), E-0010 already reports the paired comparison. With 200 archived key–value retrieval items per target and one generation run per configuration, knapsack minus `s0le` contributed **−0.125** and **−0.0625** eight-family macro points at 5.155 and 5.762 GiB. The paired 95% interval upper endpoint was **+0.125 points** at each target. At 4.548 GiB the contribution was **+2.375 points**. Use these estimates to deprioritize lookup as an explanation of the archived target wins and keep formal claim status pending because the available record gives no preregistered practical cutoff. Keep the 4.548 GiB follow-up tied to C-0043 (key collision), C-0054 (position capture), and C-0055 (suffix-copy corruption). For the suffix hypothesis, use saved generations and logits first to distinguish complete rival values from failures after a correct prefix. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0010/results/full/contributions.json] [OBS:knowledge/claims.jsonl] [INFER]

The grid correction is the immediate verdict dependency. Among research gaps, rank complete-answer readout first and record identifiability second. The fidelity comparison can wait for evidence that the synthetic lookup contrast survives complete decoding. [INFER]

```searches-jsonl
{"query":"language model quantization fidelity ranking reversals same mixed precision allocations input distributions calibration downstream prompt length quantization layer sensitivities","where":"web","purpose":"Check for prior evidence on input-dependent error rankings of fixed mixed-precision configurations.","found":[{"id":"arXiv:2607.23047","title":"MixQuant: Adaptive Mixed-Precision Quantization for Large Language Models","relevance":"partial","note":"Studies sensitivity to upstream bit widths."}],"conclusion":"The retrieved study does not test the same fixed joint allocations at matched positions on prose and lookup prompts."}
{"query":"Directly fetch arXiv:2502.04420, arXiv:2402.14499 and arXiv:2307.03172 and inspect the prompt-sensitivity and retrieval protocol sections.","where":"web","purpose":"Verify the scopes of the cache-sensitivity, first-token readout and unique-value retrieval precedents.","found":[{"id":"arXiv:2502.04420","title":"KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference","relevance":"partial","note":"Studies layer sensitivity to key/value cache quantization across prompts."},{"id":"arXiv:2402.14499","title":"\"My Answer is C\": First-Token Probabilities Do Not Match Text Answers in Instruction-Tuned Language Models","relevance":"direct readout precedent","note":"Studies disagreement between first-token and text answers in multiple choice."},{"id":"arXiv:2307.03172","title":"Lost in the Middle: How Language Models Use Long Contexts","relevance":"direct protocol precedent","note":"Uses unique keys and values and varies the position of the requested record."}],"conclusion":"Prior work supports the measurement controls. The paired effects of complete decoding and distinguishable records on intact joint allocations remain open."}
```

```verdict
pass: false
rank: []
issues:
  - id: I1
    issue: "The draft treats grid overspend as unverified, although the repository formula puts all ten archived grid configurations over their caps."
    counter_proposal: "Record the verified project-formula overspend and freeze replacements using the original grid candidate set and selection rule with exact byte eligibility before the prospective verdict."
    severity: major
  - id: I2
    issue: "The draft proposes rerunning completed work and uses a pooled synthetic reversal to motivate a claim whose classification-family prediction goes in the opposite direction on the saved panel."
    counter_proposal: "Record the per-family and prose results as descriptive and defer a matched-position, matched-length comparison until complete lookup responses establish a decision-level contrast."
    severity: major
  - id: I3
    issue: "The draft omits the complete-answer readout gap, although correct-token versus preamble pairs account for nearly all of the synthetic first-token edge at both targets."
    counter_proposal: "Replay the identical lookup prompts and orders to a frozen response boundary and estimate the paired change in accuracy using a prespecified complete-answer parser."
    severity: major
  - id: I4
    issue: "Repeated target values make output identity insufficient to identify the retrieved record on nearly all saved lookup prompts."
    counter_proposal: "Use distinguishable values and cross both queries, payload exchange and record position in the existing 4.548 GiB mechanism probe."
    severity: major
  - id: I5
    issue: "The draft gates retrieval work on an archived contribution estimate that the audited panel reweighting already provides."
    counter_proposal: "Use the saved signed contributions and intervals to set diagnostic priority, leave the formal hypothesis unresolved pending a preregistered cutoff, and inspect existing 4.548 GiB tokens and logits before new inference."
    severity: major
endorse: []
```
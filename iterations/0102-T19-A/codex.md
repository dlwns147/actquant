E-0033 (skipped-position calibration versus ordinary short calibration) stopped at input admission with zero jobs and zero GPU-hours. I verified that the two reported missing inputs exist at their host paths. That supports a path-resolution explanation, while the engine’s admission behavior and the container mount still need to be checked. C-0122 (skipped-position ranking transfer) remains untested, and the next stage should repair admission and verify the one-item command. [OBS:results_inbox/E-0033/audit.json] [OBS:results_inbox/E-0033/exec_report.md] [INFER]

## Analysis

**Locked test.** E-0033 planned to rank eight fixed Qwen3-8B allocations under a 5.762 GiB cap using 64 synthetic calibration queries. Both selectors would process the same 16,320 prompt tokens, with one selector inserting an 8,192-position gap in the position indices. The two picks would then be compared on 128 independent dense queries with 24,512 prompt tokens and a 64-token decoding allowance. The dense ranking for all eight allocations would provide the reference for both calibration rankings. [OBS:results_inbox/E-0033/prereg.md]

| Locked decision | Required valid measurements |
|---|---|
| PROMOTE | All four win rows pass and neither kill row passes. Dense exact-match gain over ordinary short calibration must be above 10 percentage points, its paired 95% lower bound above zero, skipped calibration’s Spearman rank correlation with the dense ranking above 0.60, and its correlation gain over ordinary calibration above 0.20. |
| KILL | Either the paired 95% upper bound on exact-match gain is below zero or the two locked allocation hashes are identical (`same_pick` above 0.5). |
| Unresolved | Mixed results, incomplete execution, or a failed sanity check leave the hypothesis hypothesized. |

The table follows the locked `above` and `below` directions. The engine recorded `verdict: "none"` with the reason `not runnable as written (admission check)`, and its audit classified the run as `infeasible`. No win or kill row can be evaluated. The generated experiment summary displays `<` for the four win rows and the same-pick row, where the locked preregistration specifies `above`. That discrepancy had no effect on this run. [OBS:results_inbox/E-0033/prereg.md] [OBS:results_inbox/E-0033/verdict.json] [OBS:results_inbox/E-0033/audit.json] [OBS:results_inbox/E-0033/poc.md]

**Raw evidence and deviations.** The inbox contains no raw results directory. The audit records zero jobs, zero audit rounds and 0.0 measured GPU-hours. Neither registered query seed produced recorded scores. Per-seed results, means, spread, paired intervals, rank stability, generated tokens and logits are unavailable. The report agrees with the audit on non-execution. Its `sanity_test_passed: false` records that the one-item test did not pass through admission, with no evidence that an inference assertion ran. The preregistration matches its lock checksum. Execution stopped before the smoke test, so the implementation and measurement checks remain unverified. [OBS:results_inbox/E-0033/] [OBS:results_inbox/E-0033/audit.json] [OBS:results_inbox/E-0033/exec_report.md] [OBS:results_inbox/E-0033/prereg.lock]

**Most likely blocker.** The execution report names the relative path `tests/rloop/e0013_frame.py` and the container checkpoint path `/SSD/huggingface/Qwen/Qwen3-8B/`. A read-only check found the helper under `/login2-data/leesangjun/SJ/actquant/search/` and the checkpoint directory under `/data-store1/leesangjun/SSD/huggingface/Qwen/`. The `/SSD/...` spelling did not resolve on the analysis host. Those checks support a mismatch between the paths checked at admission and the paths used at runtime. They leave the exact admission resolver behavior and checkpoint visibility inside the container open. [OBS:results_inbox/E-0033/exec_report.md] [OBS:/login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0013_frame.py] [OBS:/data-store1/leesangjun/SSD/huggingface/Qwen/Qwen3-8B/] [INFER]

## Open questions

- **Can the unchanged comparison run?** Check the corrected host paths with the engine’s admission resolver at zero GPU-hours. Then use one instrumented query per split to verify the container checkpoint mount, identical ordinary and skipped token hashes, matched skipped and dense tail indices, contiguous physical cache slots, the zero-gap replay, and the metric fixtures. Time the smoke test before committing to the 2,048 scheduled allocation-query evaluations under the original 24 GPU-hour cap. [OBS:results_inbox/E-0033/prereg.md] [INFER]
- **Would a valid run distinguish the scientific alternatives?** Stable dense split-half ranks with little improvement from skipping would weaken the positional explanation and leave intervening content and cache occupancy as plausible contributors. Unstable dense ranks would make weak separation or item noise plausible. With zero measurements, neither interpretation has empirical support from E-0033. [OBS:results_inbox/E-0033/prereg.md] [INFER]

## Ranked shortlist

1. Repair input admission and validate the one-item command. This directly addresses the observed blocker at zero GPU-hours for the path check, followed by one smoke job whose runtime is unmeasured. [INFER]
2. Run the original comparison after the smoke test and cost projection pass. The closest archived attempts evaluated deployment-length prose loss or changes in the highest-scoring attention key. The locked comparison instead intervenes on positions in identical prompts and judges complete generated answers from frozen allocations. [OBS:knowledge/graveyard.jsonl] [OBS:results_inbox/E-0033/prereg.md]

## Knowledge updates

Keep C-0122 hypothesized. E-0033 documents an admission failure and supplies no scientific evidence for a claim update or a new observation claim. No queued experiment belongs to this thread, so there is no cancellation to propose. [OBS:results_inbox/E-0033/audit.json] [OBS:PROMPT.md]

```threads
threads:
  - problem: C-0117
    key_hypothesis: C-0122
    key_solution: null
    why: "Skipped-position calibration directly tests whether inexpensive short prompts can select a better compression allocation for longer contexts."
```

```refs-jsonl
{"id":"arXiv:2309.10400","title":"PoSE: Efficient Context Window Extension of LLMs via Positional Skip-wise Training"}
{"id":"arXiv:2611.29664","title":"Position-Skipped Distillation of Sparse-Attention Indexers: Train Short, Serve Long"}
```

```searches-jsonl
{"query":"https://arxiv.org/abs/2309.10400","where":"arXiv","purpose":"Verify prior work carried over into the length-transfer research overview.","found":[{"id":"arXiv:2309.10400","title":"PoSE: Efficient Context Window Extension of LLMs via Positional Skip-wise Training","relevance":"partial","note":"Demonstrates positional skipping for context extension during training."}],"conclusion":"The paper establishes a training use of position gaps and leaves frozen compression allocation ranking untested."}
{"query":"https://arxiv.org/abs/2611.29664","where":"arXiv","purpose":"Verify the closer prior work on position skipping and quantized attention indexers.","found":[{"id":"arXiv:2611.29664","title":"Position-Skipped Distillation of Sparse-Attention Indexers: Train Short, Serve Long","relevance":"partial","note":"Uses position gaps for training sparse-attention indexers and separately studies indexer key quantization."}],"conclusion":"The paper leaves the ranking of frozen joint weight, cache and pruning allocations by dense exact-answer accuracy untested."}
```

~~~brief
**What changed.** E-0033 (the skipped-position calibration test) stopped at input admission before using any graphics processing unit time.

**Question.** Can short prompts with long-distance position indices select a better Qwen3-8B compression allocation than the same prompts with ordinary positions?

**Result.** The engine rejected two input paths before launching a job. Both inputs exist at their host paths. We don’t know yet whether the engine accepts those paths or whether the checkpoint is visible inside the job container.

**Why we think so.** The engine audit recorded zero jobs, and a read-only host check found the two inputs. The hypothesis remains untested.

**What would prove it wrong.** Under the registered rule, identical allocation choices or a paired 95% upper confidence bound below zero for the skipped selector’s dense exact-match gain would reject improvement in this test.

**Disagreements.** None recorded for this analysis.

**Next.** Check admission with host paths at zero GPU-hours, then run the one-item smoke test. Use its timing to decide whether the full comparison fits the 24 A100 GPU-hour cap.
~~~

~~~research-md
# Does compression ranking transfer to longer contexts?

## Problem

C-0117 (compression ranking transfer across lengths) asks whether inexpensive short contexts can guide joint allocation of weight precision, key and value cache precision, and pruning at longer deployment lengths. The current pilot compares two selectors on the same eight Qwen3-8B allocations under a 5.762 GiB memory cap.

## What is established

The verified paper *PoSE: Efficient Context Window Extension of LLMs via Positional Skip-wise Training* (arXiv:2309.10400) demonstrated that gaps in position indices can expose short training sequences to longer distances. *Position-Skipped Distillation of Sparse-Attention Indexers: Train Short, Serve Long* (arXiv:2611.29664) used position gaps to train attention indexers and also studied indexer key quantization. The effect on how frozen compression allocations rank by full-answer accuracy remains an open empirical question. [PoSE](https://arxiv.org/abs/2309.10400) [Position-Skipped Distillation](https://arxiv.org/abs/2611.29664)

E-0033 (ordinary versus skipped-position calibration) failed the engine’s input admission check before launching any job. A host check found the memory helper and checkpoint directory at their host paths. The experiment produced no audited scientific result.

## Current hypotheses

C-0122 (skipped-position ranking transfer) remains hypothesized. Rotary position embeddings change how query and key vectors interact at different distances. A position gap could therefore change which allocations preserve correct answers even when the prompt tokens stay fixed. The registered test compares choices locked from 64 synthetic calibration queries against ordinary short calibration on 128 independent dense queries. Promotion requires a gain above 10 exact-match percentage points with a positive paired 95% lower bound, a Spearman rank correlation above 0.60 with the dense ranking, and a correlation improvement above 0.20. Identical choices or a paired 95% upper bound below zero trigger rejection for this test.

Dense insertion also introduces competing content and increases cache occupancy. Either could affect which allocation wins. If the dense ranking itself is noisy, its agreement across two fixed item halves will help diagnose that limitation.

## Tried and dropped

Earlier project attempts using deployment-length prose loss, changes in the highest-scoring attention key, and broad historical length checks missed their adoption gates. The current pilot tests whether a position intervention changes the choice of allocation and improves complete generated answers on fresh synthetic items.

## Open questions and next step

We don’t know yet whether the engine resolves the host dependencies or whether the container can load the checkpoint and honor the requested position indices with contiguous cache slots. Check host admission first, then run the instrumented one-item test. If those checks pass and the projected cost fits the 24 A100 GPU-hour cap, run the original comparison. Any positive result would cover one pool, one model, one synthetic task and one memory budget. The benchmark comparison against both grid search and knapsack remains open.
~~~

The admission failure warrants stage D. A path-only repair preserves the value of the locked comparison, and the smoke test can establish whether the runtime and cost permit it. [INFER]

```vote
next: D
focus: [C-0122]
reason: "Repair input admission and validate the one-item command so C-0122 (skipped-position ranking transfer) can be tested with its registered comparison."
est_cost_gpu_h: 0
unresolved_fatal: ["E-0033 (skipped-position calibration) failed input admission, and the corrected paths and container checkpoint mount have yet to pass a smoke test."]
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: normal
escalate: false
escalate_reason: ""
```
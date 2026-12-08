Three of this thread's experiments (E-0010, E-0011, E-0012) are running and nothing is in the inbox yet, so voting S8 now would only mean waiting. The queue has room for 24 more experiments, so slots are not the constraint. Most of the panel, byte-recount and probe questions are already designed and queued. The useful next step is to sharpen the hypotheses those results will judge.

Two need work before results arrive. C-0043 (compressed keys collide, so two keys retrieve the same record) has only a conditional design. Whether it is worth running depends on how much the json_kv key–value retrieval task contributes to the score gap. Its record-following, position-following and obsolete-value predictions (the last shared with C-0044) should be pinned down now. C-0039 (error in answer-discriminating directions) and C-0042 (answer stability under shuffling) can both be true. We need, in advance, a statement of what result in prompts where they disagree would weaken each one.

C-0045 (early stopping after a correct answer prefix) stays parked until stored generations give qualifying evidence. I don't propose any kills, because no claim has been tested yet. I see no reason to split: T07–T09 already own their own branches, and the remaining claims share the queued experiments.

```vote
next: S3
focus: [C-0043, C-0039, C-0042, C-0037]
reason: "Our three queued experiments are still running and the inbox is empty. Rather than wait, we should sharpen the hypotheses those results will judge. Specifically: tie the key-collision design (C-0043) to the json_kv retrieval-task contribution, and state in advance what would count against the answer-direction error claim (C-0039) and the shuffle-stability claim (C-0042) on prompts where their rankings disagree."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: high
escalate: false
escalate_reason: ""
```
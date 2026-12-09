# Gate review: batch 261209-1043-pi-t1-QPLL (1 candidate)

**Verdict: K1 should be rejected.** As a question it is incremental: it amounts to "does a small held-out dev set from the same task predict test accuracy better than a generic divergence score?" The details follow.

## K1: does a task-matched teacher-forced gold log-prob rank configs within a memory cap?

### 1. Nearest results, and what they already predict

**Published work.** The field already believes perplexity and KL on prose are weak proxies for downstream ability, and already moves to task-specific signals:
- Jaiswal et al., LLM-KICK (arXiv:2310.01382) argue that perplexity fails to capture compression damage and recommend task-based evaluation.
- "Accuracy is not all you need" (arXiv:2407.09141) shows that answer flips cancel out in aggregate accuracy.
- Recent mixed-precision work reports that ranking layers by perplexity sensitivity is close to random with respect to reasoning-task sensitivity ([2609.34866](https://arxiv.org/pdf/2609.34866)).
- Task-aware calibration for quantization already exists ([2607.00908](https://arxiv.org/pdf/2607.00908)).

So a "win" is what a reviewer expects: same-distribution dev-set likelihood beats prose divergence. That is ordinary validation-set model selection, not a new finding.

**Internal record.**
- **G-0005:** "answer-token scoring still failed the ordering." Its revive_if requires a new mechanism, and K1 offers none. It is the same answer-token likelihood read within a cap instead of pooled.
- **G-0058:** a task-like probe panel costing about 150 times J's cost lost to J (RULER .221/.422 vs .428).
- **E-0062 analysis.md:** already reports the same-item gold_lp column (triviaqa 5.155 ρ 0.90, clinic150 0.85). Repeating it on disjoint items is a held-out re-measurement of the same association.

### 2. Failure patterns: `remeasure`, `association-as-mechanism`, `wording-only`

- **The "mechanism" is a relabelled association.** "The damage is task-specific" adds no prediction beyond "a sample of the target distribution predicts the target distribution."
- **The rival is not a rival account.** "Item-shared noise" is a reliability statement, not a mechanism.
- **The charter excludes this.** The user's 12-09 direction says a score must capture *what actually moves each benchmark*, "not data" ("데이터 같은 걸 말하는게 아니라 실제로 무엇때문에 성능이 오르는지"). A held-out mini-benchmark scored by gold likelihood is exactly a data proxy. It reflects each benchmark because it *is* a smaller copy of the benchmark.

### 3. Teacher forcing hides the failure events E-0062 shows

The misordered pairs in E-0062 are generation-path events:
- **kilt:** looping on the "[answer]" template until the length cap (`hit_max_wrong`).
- **json_kv:** a suffix copy error that then repeats ("…ba96-24de3bcc-f316-…"). In the failing config the first token of the copied value had gold_lp −0.00 (and −0.13 in another failing item), so the error starts mid-span.

Teacher-forced span log-prob conditions on the correct prefix. It therefore cannot see errors that compound, which is where much of the within-cap accuracy spread comes from. It would partly track these failures, but through the first-token template preference, which is a format/termination mechanism the candidate never names.

The version worth asking would model *that* mechanism directly: whether quantization shifts the model toward echoing the template or failing to terminate, and how that propensity scales with error on specific layers. That would be a different candidate with a real prediction.

### 4. Cost makes it unusable as a search score (settled now)

- The candidate's own estimate is 7 GPU-h for 43 configs, i.e. about 0.16 GPU-h (about 10 GPU-min) per config.
- The archive search evaluated 10,520 configs. At that scale this score costs about 1,700 GPU-h, more than the whole charter budget of 1,500.
- Even a 1,000-evaluation search costs about 160 GPU-h, more than the 64 GPU-h cap per experiment.

So "the search method is built on it" cannot happen. At most it could re-rank a shortlist at the end, which is a selector — §2b lists one over the existing verdict-scored pool as weak for this project. The user asked for an *efficient* score.

### 5. Can the test decide? Mostly, so this is not why it fails

I derived each cell's reliability ceiling from the analysis.md table. Per-config paired noise is about paired SE/√2, compared with the within-cap standard deviation of accuracy:

| Cell | Best attainable ρ |
|---|---|
| kilt cells | about 0.79–0.83 |
| triviaqa | about 0.87–0.90 |
| banking77 at 5.762 | about 0.6 |
| clinic150 at 5.762 | about 0.71 |
| json_kv | about 0.96 or higher |

With 21 configs, "lower 95% bound > 0.2" needs an observed ρ of about 0.6 or more. That is reachable for most cells, but only marginally for banking77 at 5.762. The test could resolve, so feasibility is not what sinks it.

### 6. Contribution if it wins, and if it loses

- **Win:** "A same-task dev set's gold likelihood ranks quantized configs at equal memory better than prose JSD." A main-venue reviewer would call that incremental and expected (see the LLM-KICK line of work), and it costs too much to drive a search.
- **Lose:** "Within-cap differences on 100 items are near the noise floor." E-0062 already indicates this: only 10–37% of within-cap pairs are separable.

Either way, no search method or theory follows.

```gate
gate:
- {id: "K1", verdict: REJECT, class: incremental, pattern: "remeasure; association-as-mechanism; wording-only", parent: "G-0005 (answer-token scoring failed ordering); E-0062 gold_lp column", nearest: "LLM-KICK arXiv:2310.01382; arXiv:2407.09141; task-aware quantization arXiv:2607.00908; G-0005, G-0058, E-0062", reason: "Held-out validation of the gold_lp association E-0062 already reports; the rival is item noise, not a mechanism. A same-distribution dev-set likelihood is the data proxy the user's 12-09 direction excludes ('not data, what moves the score'). Teacher forcing hides the compounding failures E-0062 shows (template loops, repeated copy errors). At ~0.16 GPU-h/config, an archive-scale search (~10.5K configs) costs ~1,700 GPU-h, above the 1,500 GPU-h charter budget, so it cannot be a search score. G-0005's revive_if (a new mechanism) is not met.", contribution: "A same-task dev set's gold likelihood ranks quantized configs at equal memory better than prose JSD (expected; validation-set selection, too costly to drive search)."}
```

Sources:
- [AMQ: AutoML for Mixed-precision Weight-Only Quantization (arXiv:2509.12019)](https://arxiv.org/html/2509.12019v1)
- [From Attention Sensitivity to Layer Role: Revisiting Mixed-Precision Quantization of Transformers (arXiv:2609.34866)](https://arxiv.org/pdf/2609.34866)
- [Beyond Activation Alignment: The Alignment-Diversity Tradeoff in Task-Aware LLM Quantization (arXiv:2607.00908)](https://arxiv.org/pdf/2607.00908)
- [NVIDIA AutoQuantize](https://nvidia.github.io/Model-Optimizer/pr-preview/pr-2211/announcements/autoquantize.html)

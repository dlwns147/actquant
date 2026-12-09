```gaps
gaps: []
```

**Dropped the shared-prefix majority-vote question.** The first-pass test can detect an effect of changing the prefix encoding, but a positive result would leave the allocation decision unresolved. For a binary question with three conditionally independent voters, let \(p_r\) be the probability of a correct answer under prefix encoding \(r\). Sharing one encoding gives expected vote accuracy \(E[3p_r^2-2p_r^3]\). Drawing an independent encoding for each voter gives \(3E[p_r]^2-2E[p_r]^3\). These can differ even when encoding affects only the probability of finishing before the token cap. Regrouping the same answers preserves single-answer accuracy exactly, yet a vote gain still cannot identify a shared wrong-record error as its cause.

The second source makes that alternative concrete. In E-0065, 79–85% of Qwen3.5-2B thinking runs reached the 4,096-token cap even in BF16, and about 40% of capped traces already contained the gold answer. E-0066 reports that KV2 and S8-RTN damage grew with generation length. The strongest evidence *for* a prefix-content mechanism is audited E-0058, where widening stored keys rescued 15 of 19 wrong-record answers at 32K and introduced one new error. That result establishes that stored keys can change record identity on individual lookups. It supplies no estimate of how often sampled branches choose the same wrong record.

The proposed intervention also compares three randomized encodings, while both proposed deployment configurations reuse one fixed encoding. I could verify neither a paper nor a project observation connecting the regrouping effect to a reversal between two such configurations at equal physical memory. The published memory-frontier study already evaluates majority voting as a deployment endpoint. Measuring that endpoint again would leave the proposed mechanism unresolved. [Memory-frontier study, Fig. 7](https://openreview.net/pdf?id=b6qQmQ2F13)

```searches
searches:
- query: "LLM inference self consistency shared prefix KV quantization independent cache realizations correlated majority vote conditional on problem difficulty quantized ensembles stochastic rounding output answer voting same model"
  where: "Web search of arXiv, OpenReview and conference proceedings"
  hits: ["OpenReview:b6qQmQ2F13 Not All Bits Are Equal: How Model Scale Changes Memory-Optimal Reasoning", "arXiv:2611.22243 From Token Changes to Task Failures: Bit Flips in a Shared KV-Cache Block"]
  open: "The first study measures vote accuracy under memory constraints. The second measures which changed responses become wrong after a shared-block perturbation. Neither retrieved passage links independently re-encoded prefixes to an allocation reversal with a single deployed encoding."
- query: "Qwen3.5 low bit quantized reasoning majority vote token budget truncated responses self consistency KV cache reasoning length termination ensemble accuracy 2026 long generation"
  where: "Web search, followed by the arXiv abstract"
  hits: ["arXiv:2606.02011 Extreme Low-Bit Inference in Reasoning Models: Failure Modes and Targeted Recovery"]
  open: "Generation failure provides a concrete rival on final-answer accuracy. The paper studies Qwen3 low-bit reasoning and does not isolate prompt-KV rounding in Qwen3.5."

refs:
- {id: "arXiv:2606.02011", title: "Extreme Low-Bit Inference in Reasoning Models: Failure Modes and Targeted Recovery", url: "https://arxiv.org/abs/2606.02011", checked: "2026-12-09"}

papers:
- {id: "arXiv:2606.02011", title: "Extreme Low-Bit Inference in Reasoning Models: Failure Modes and Targeted Recovery", date: "2026-06", result: "On MATH-500, loop rescue raised two-bit Qwen3-8B accuracy from 17.2% to 74.2%. Planning plus loop rescue raised Qwen3-32B accuracy from 65.0% to 87.2%.", assumption: "A repetitive trace can sometimes be recovered by committing to an earlier answer or using an FP16 fallback.", endpoint: "Final-answer accuracy per problem and end-to-end inference speed.", open: "The intervention combines stopping and precision changes. It does not estimate a shared-prefix contribution to vote accuracy.", contradicts: ""}
```
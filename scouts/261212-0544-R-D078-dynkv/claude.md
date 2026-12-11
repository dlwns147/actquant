Stage 2 source read (observations). Writing up: two first-pass entries died, one new gap built from the observations.

Stage 2 kills both first-pass entries. The observations point to a different question, so I return one new gap and two leads.

**First pass 1 (key-noise bias vs. variance vs. kernel path for the retrieval cliff) is dropped.**
- **The bias part is already tested here and parked.** E-0065 found the Jensen bias of KIVI KV2 keys is constant within a key group and only shifts mass toward the BF16 window. It accounts for 7–15% of the perturbation, and zero-byte corrections recovered about 0 of the dev gap (C-0152 parked).
- **The endpoint isn't where this project loses.** Retrieval sits near ceiling on the hybrid (E-0054: NIAH 16K at KV2 is 0.96; E-0068: retrieval at 16K/64K is at ceiling). Under G-31 the loss is long generation.
- **What's left is a variant.** The dither arm alone would test a rounding variant, so it goes under leads.

**First pass 2 (KV read error carried into the recurrent state; an allocator weighted by state survival) fails the counterexample test as an allocator.**
- In E-0097 four allocations picked by different scores, including progressive, land within 2 points of each other. A survival-weighted per-layer allocator would very likely land in that same tie.
- E-0096 p5 shows KIVI-4 adds only +0.0003 nats/token with an FP32 state.
- The question of whether the state carries the error survives as one arm of the new gap.

```gaps
gaps:
- title: "Is non-termination under low-bit KV carried by the generated text, the low-bit cache rows, or the recurrent state those rows fed?"
  root_question: "When low-bit KV makes a long reasoning run fail to finish, is the failure already fixed in the generated text, carried by the low-bit cache rows, or carried by the recurrent state written through low-bit reads, judged by whether a high-precision continuation still finishes after the swap?"
  contribution: "If the text carries it: KV precision only matters while the trajectory is forming. Equal-memory allocators that differ in where error sits but not when it enters should tie, which explains E-0097. Dynamic KV methods should spend bits early in generation, and row-repair or upgrade methods (QEvict-style recoverable windows, host-copy page upgrades, progressive re-quantization of old rows) cannot fix reasoning. If the rows or state carry it: upgrade or recompute-on-demand of old rows is the lever, and progressive downgrading of old rows (PM-KVQ) is aimed at the wrong time. Authors of KV allocators and progressive schedules, and serving systems with fidelity tiers (ElasticKV), would change what they spend bytes on."
  source_type: "bridge (our observation x a paper's account)"
  source: "(1) Observation E-0097 (Qwen3.5-4B, 400 MATH at 32K): knapsack short-KL 71.8, grid 72.2, knapsack long-dNLL 71.8 and progressive 70.2 all sit about 13 below FP 85.2. The swaps between them are almost all capped<->correct (29 vs 28). Without it there is no unexplained tie, and the question loses its 'why allocation does not matter' stake. (2) Observations E-0098, E-0077: at fixed W4 the KV2 loss is about 10.5-14.5 points and concentrates in long runs. Together these define the eligible units and their count; without them the power estimate is a guess. (3) Observation E-0078: progressive KV4->KV2 beats static KV2 at equal peak (+0.108 [0.033, 0.183]). The text account predicts this gain (precision in the early part of generation), while E-0097's progressive arm tied. Without it, the text account has no positive anchor. (4) arXiv:2612.11997 abstract: 'compressed models start loops from states that the dense model leaves' (weights only). This gives the rival that the model, not the text, sustains the loop. Without it, only PM-KVQ's premise backs the rows side. (5) arXiv:2505.18610 PM-KVQ: cumulative cache error is the reason precision changes with length. This is the published rows-carried account. (6) arXiv:2611.38968: 'KV errors are committed once' predicts the state-swap arm recovers nothing. Without it the state arm has no rival and should be cut. Frontier rows: Dense #5 (PM-KVQ) and Hybrid #2 (GGA, whose §6 leaves the cause of repetition and excess length unresolved). GGA names the frontier row but does not shape the test, so it is not a source."
  first_pass: "New in stage 2. It absorbs first-pass entry 2: the KV->state transport question becomes the state arm. E-0097 killed the allocator form of entry 2, and E-0065 killed entry 1."
  thesis: "new: for reasoning under low-bit memory, which of text, rows or state carries the failure determines whether dynamic KV methods should act on time-of-write (early generation), on old rows (upgrade/recompute), or on the recurrent state."
  hypothesis: "Text-carried drift. Each low-bit read adds a small per-token drift (E-0096 p4: +0.018 nats/token TF -> -19 points free generation; E-0073: teacher-forced dNLL ranks cap rate at rho .77-.93, stop-logit drop has the wrong sign). The drift is absorbed into self-generated tokens that steer later reasoning away from closing. Prediction: on eligible items, re-prefilling the KV2-written text with BF16 rows and FP32 state, then continuing in BF16, recovers termination on at most about 20% of items more than the numerics-only perturbation control. Swapping in the A0-written text of the same length, even with KV2 rows, recovers at least about 60%."
  rival: "Rows/state-carried (PM-KVQ's cumulative cache error; 2612.11997's model-state loop account carried over to KV). Prediction: keeping the KV2 text but replacing rows (and state) with BF16 re-prefill recovers at least about 50% of eligible items, while A0 text on KV2 rows inherits the cap. Within that, 2611.38968's 'committed once' predicts that replacing only the recurrent state (KV2 rows kept) recovers no more than the control. A transport account predicts it recovers a sizeable share."
  estimand: "On eligible items, the share of KV2-capped runs that finish when only the text is swapped versus when only the rows (and, separately, only the state) are swapped, each net of the numerics-only perturbation control."
  poc: "Qwen3.5-4B, W4 awqclipstd, FP32 state in every arm, KIVI+Hadamard KV2 vs BF16 KV (A0) on the packed engine, think mode, 32K cap, greedy. Units: fresh MATH L3-5 items not in E-0090/E-0096/E-0097/E-0098 sets. Run A0 and W4+KV2 on about 700 items. Eligible = A0 finishes and KV2 caps. From E-0098/E-0097 rates, expect about 80-120 eligible. Branch step t = min(4K, loop_onset - 512), where loop onset is the first repeated 64-gram in the KV2 trace; a second t at 0.5x onset. Arms continue in BF16 for new rows: (a) KV2 text + original KV2 rows + carried state; (a2) KV2 text + original KV2 rows + state recomputed by BF16 re-prefill; (b) KV2 text + BF16 re-prefill rows + state; (c) A0 text truncated at t + KV2-quantized re-prefill rows; (d) A0 text + BF16 rows (sanity: should finish); (f) numerics control: KV2 text, KV2 rows re-prefilled (chunked), KV2 continuation. Scorer: production MATH grader plus cap flag. Paired per item. With n=100, the binomial SE on a share is <=0.05 and on a paired difference <=0.07. Cost: about 21M generated tokens for screening plus about 12M for branches, roughly 15-20 A100 GPU-h, under the 64 GPU-h cap."
  win_kill: "Text-carried WIN: (b)-(f) <= 0.20 and (c) recovery >= 0.60 at both t values. Result: drop row-upgrade and recompute methods for reasoning, explain E-0097's tie, and build a time-of-write KV schedule (bits spent early in generation) against PM-KVQ at equal measured peak. Rows WIN: (b)-(f) >= 0.50 and (c) <= 0.30. Result: an upgrade-on-demand or recompute-of-old-rows method against PM-KVQ/QEvict at equal peak; progressive downgrading of old rows is the wrong direction. State transport: (a2)-(f) >= 0.30. Result: KV allocation on hybrids must price the state that low-bit reads feed, which revives first-pass entry 2 with a measured effect. Thresholds are set at about 3 SE so no outcome is ambiguous at n=100; if every arm sits within 0.15 of (f), the run is chaotic from any perturbation and none of the three accounts is decided (kill). Counterexample guard: if the rows account is true but the KV2 text already contains a loop at t, the text WIN would fire falsely. The loop-onset rule for t and the second, earlier t block this, and the (f) control blocks 'any perturbation rescues'."
leads:
- Dithered vs. plain int4 keys at equal bytes on dense Qwen3 32K recall (left over from first pass 1 after E-0065). Only worth running if Qwen3's 32K recall loss (charter §6) turns out to be bit-width independent.
- ElasticKV (arXiv:2609.33536) degrades fidelity under pressure with only TTFT measured. If the text-carried account wins, pressure-driven downgrades late in a run would be nearly free and early ones costly. That is testable once the gap above is decided.
```

```searches
searches:
- {query: "quantized model reasoning trace continued by full-precision model re-prefill non-termination recovery prefix swap KV cache quantization 2026", where: "web/arXiv (extended)", hits: ["arXiv:2510.10964 Not All Bits Are Equal: Scale-Dependent Memory Optimization Strategies for Reasoning Models", "arXiv:2606.15682 ReQAT", "arXiv:2504.04823 Quantization Hurts Reasoning?"], open: "no study swaps the text, cache rows or state of a capped low-bit-KV run into a full-precision continuation"}
- {query: "arXiv:2612.11997 abstract check", where: "arXiv", hits: ["arXiv:2612.11997 How Compression Breaks Long Chain-of-Thought: Collapse, Dilation and Non-Termination"], open: "weights and pruning only; the abstract names no swap procedure behind 'loops start from states the dense model leaves'; KV quantization untested"}
refs:
- {id: "arXiv:2612.11997", title: "How Compression Breaks Long Chain-of-Thought: Collapse, Dilation and Non-Termination", url: "https://arxiv.org/abs/2612.11997", checked: "2026-12-12"}
- {id: "arXiv:2510.10964", title: "Not All Bits Are Equal: Scale-Dependent Memory Optimization Strategies for Reasoning Models", url: "https://arxiv.org/pdf/2510.10964", checked: "2026-12-12"}
- {id: "arXiv:2606.15682", title: "ReQAT: Achieving Full-Precision Reasoning Accuracy with 4-bit Floating-Point Quantization-Aware Training", url: "https://arxiv.org/abs/2606.15682", checked: "2026-12-12"}
papers:
- {id: "arXiv:2606.15682", title: "ReQAT: Achieving Full-Precision Reasoning Accuracy with 4-bit Floating-Point Quantization-Aware Training", date: "2026-06", result: "W4A4KV4 PTQ/QAT degrades reasoning severely; ReQAT (training) recovers it", assumption: "training-time fix", endpoint: "reasoning accuracy", open: "which memory carries the failure at inference", contradicts: ""}
```

**What I could not check:**
- **arXiv:2612.11997.** I only read the abstract. I could not see whether it contains a dense-takeover experiment, or what its loop-onset criterion is.
- **E-0079.** The line "KV2's cost is the 2-bit read itself" is a one-line summary. If it came from a swap of reads against rows, it may already partly answer the rows arm. The gate should check this against the record.
- **Eligible-item count.** The estimate of 80–120 assumes the discordance rates in E-0097/E-0098 carry over to fresh items.
- **ElasticKV (arXiv:2609.33536).** Its quality results come from the abstract only.

Sources:
- [arXiv:2612.11997](https://arxiv.org/abs/2612.11997)
- [arXiv:2510.10964](https://arxiv.org/pdf/2510.10964)
- [ReQAT, arXiv:2606.15682](https://arxiv.org/abs/2606.15682)
- [arXiv:2504.04823](https://arxiv.org/pdf/2504.04823)
- [mlx-beam PR #13](https://github.com/p4ik/mlx-beam/pull/13)
- [kvpress PR #338](https://github.com/NVIDIA/kvpress/pull/338)
- [arXiv:2610.39853](https://arxiv.org/pdf/2610.39853)

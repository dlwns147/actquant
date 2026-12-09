Two of my three stage-1 entries die against the observations. One survives in revised form, and the observations open one new gap; the new gap ranks first.

**Entries that died**
- **Stage-1 #1 (write erasure, and allocating state bits to minimise erased write mass).** Our own data kills it:
  - E-0050 (audit pass) already tested an erased/reversed-update score (DIR). It allocates far worse than GGA: 4-bit accuracy 0.050 vs 0.190.
  - Removing reversals at a fixed error norm changes nothing (NLL difference −0.0003 [−0.0008, +0.0002]).
  - Erasure is a rounding bias, so unbiased rounding should cure it. But zero-byte Weyl dither does not recover RTN's loss at about 4.75 b (E-0067). Erasure can explain bf16 and 8-bit results (E-0063), not low-bit ones.
- **Stage-1 #3 (needle cliff that doesn't depend on bit width).** It rested on an unnamed implementation, so it mostly defends against an artifact.
  - E-0051 shows packed and fake quantisation change individual outputs but not accuracy on our stack. That weakens the kernel-path rival without testing the paper's own stack.
  - The other rival I can see, "upstream writer error sets a floor" (E-0058), is already the project's writer-versus-storage thread (map search line 260). The gate would reject it as a duplicate.

```gaps
gaps:
- title: "Low-bit recurrent-state damage to hybrid reasoning sits in short-time-constant heads (recent content read by the commit decision), not in slow heads"
  root_question: "In hybrid linear-attention models at about 4-5 bits of state, are reasoning losses (non-termination) caused by error on recently written content in fast-decaying heads, rather than by error kept longest in slow heads, which every current state quantizer protects?"
  contribution: "If it holds: at equal state bytes, spending precision on the fastest-decaying heads, chosen from weights alone with no calibration, matches gradient-aware allocation with a write buffer (GGA+PW) and beats slow-head protection. The slow-head design of LoReS, PACE, DAMP and Low-Bit Recurrent States (2609.30950) would then be wrong for reasoning. Hybrid serving stacks would change which heads get bits and drop calibration-heavy allocators."
  source_type: "bridge (our observation x a paper's account) + lit-lit"
  source: "arXiv:2610.39931 (HTML, read to 100k chars): an 8-token FP8 pure-write window (PW-S8) lifts GGA@44 from 50.92/67.26% to 69.83/78.63%. The paper never splits heads by decay and has no decay-based baseline. Without it, the only published sign that very recent writes carry the damage disappears, and so does the strongest comparator. || arXiv:2611.01864 LoReS and arXiv:2610.29545 PACE (abstracts): protect slowly decaying heads, or the heads that 'retain rounding error longest'. Without them there is no rival rule and no S arm. || E-0067: the PW-S8 buffer's +0.15 gain concentrates in short-time-constant heads, and Weyl does not recover RTN at ~4.75 b. This is the observation that motivates the hypothesis; without it the fast-head locus is a guess. || E-0064 / E-0065: quantized GDN state mainly changes whether thinking terminates before the cap, and in BF16 about 40% of capped runs already contain the gold answer. Without these the endpoint would be accuracy alone, not termination plus 'gold present but uncommitted'. || E-0050: erasure/direction scores lose to GGA. Without it, an erasure arm would have to be added."
  first_pass: "Comes from stage-1 #1. The observations killed the erasure mechanism (E-0050, E-0067) but placed the PW gain in fast heads, which reverses the head-ranking question."
  thesis: "T-4 (hybrid W/KV/state allocation): it decides how the state menu is spent across heads."
  hypothesis: "Low-bit requantization adds relative noise ε_b ≈ 2^-b to the state at every step. The commit/termination decision reads mostly content younger than about 8-32 tokens, which lives in heads with short time constants. Expected damage ≈ Σ_h w_h·ε_{b_h}², with w_h concentrated on heads whose τ_h ≤ ~32 tokens. Prediction: at uniform 4-bit plus 0.75 b/v extra, giving the extra bytes to the fastest-τ heads closes ≥ 1/2 of the accuracy gap from 4-bit to BF16 and lowers the share of runs that hit the cap without closing their thinking (cap_open_think). Giving the same bytes to the slowest-τ heads closes < 1/4."
  rival: "Retention account (LoReS, PACE, 2609.30950): accumulated error ≈ Σ_h ε²/(1−α_h²), which slow heads dominate. Protecting slow heads should beat protecting fast heads on the same accuracy and cap endpoints. Gradient account (GGA): neither decay ranking should beat GGA at equal bytes."
  estimand: "Paired accuracy difference on MATH-500 between the fast-head arm (F) and the slow-head arm (S) at exactly equal stored state bytes (codes + scales + pivots + queues). Co-primary: the cap_open_think rate."
  poc: "Qwen3.5-4B (verdict model); dev smoke on 2B. 300 fresh MATH-500 items, thinking mode, 8K cap, greedy. Six arms at the same stored bytes (~4.75 b/v, accounting as in 2610.39931 Table 3): U = uniform 4-bit at matched bytes; F = 4-bit + extra bits / PW queues on the fastest heads ranked by weight-only decay (A_log, dt_bias); S = the same bytes on the slowest heads; G = GGA; G+PW = GGA@44 + PW-S8; plus a BF16 reference. Scorer: answer extraction + cap_open_think + 'gold present in capped trace'. Precision: paired n=300 gives a 95% CI half-width of about ±0.04 (E-0050 had ±0.04 on a 0.14 difference). Estimated 15-25 A100-h; within the 64 GPU-h cap."
  win_kill: "WIN: F − S ≥ +0.06 with lower bound > 0, F − (G+PW) lower bound > −0.03, and F's cap_open_think below S's. The slow-head rule is then wrong for reasoning, and a calibration-free allocation from weights enters the hybrid search (a non-inferiority margin of 0.03 matches roughly one CI half-width). KILL: S ≥ F, or F − G lower bound < −0.03 with F ≤ S + 0.02. The retention or gradient account then stands, the PW gain is a buffer effect rather than a head locus, and bytes go by GGA. Whether the menu goes below 4 bits stays open."
- title: "Does KV compression derail long chain-of-thought by destroying the record of earlier conclusions, or by biasing the commit step read from recent context?"
  root_question: "When KV compression inflates long-CoT length, is it because the model can no longer retrieve conclusions it already derived, or because the commit decision computed from recent context is perturbed? Is that why offline attention error picks the wrong precision/breadth split?"
  contribution: "If the commit account wins, KV bytes for reasoning belong on the recent window, and the score that selects allocations for math benchmarks should be commit fidelity, not attention error. If the record account wins, bytes belong on the spans holding conclusions. This settles BreadthKV vs ThinKV and steers PM-KVQ-style progressive schedules (PI-6)."
  source_type: "lit-lit + bridge"
  source: "arXiv:2610.05685 BreadthKV: offline attention error picked the wrong width on 2/3 models; the derailment mechanism is untested. Without it the question has no published failure to explain. || arXiv:2606.00206: up to 52% of failures reach the correct answer but do not commit. This is the commit rival; without it there is no (b) arm. || E-0065: about 40% of capped BF16 runs already contain the gold. Without it the endpoint would be accuracy; with it, 'gold present but uncommitted' must be scored separately, because commit failure exists even in BF16. (E-0066's growth with generation length fits both accounts, so I dropped it as decoration.)"
  first_pass: "Stage-1 #2, largely unchanged. The observations add the gold-present-at-cap endpoint and show termination is the endpoint that moves (E-0064/E-0065)."
  thesis: "Dense W+KV lane, long-CoT (PI-6 PM-KVQ extension); a metric-first question under the 12-09 Transformer direction."
  hypothesis: "Commit account: at the first point where the compressed run diverges from FP16, restoring FP16 KV for an equal-byte recent window removes ≥ 1/2 of the excess cap share. Restoring the spans holding earlier derived conclusions removes < 1/4."
  rival: "Record account (BreadthKV's breadth argument, LazyEviction's recurring tokens): restoring conclusion spans removes most of the excess. Distortion account (RDKV / ThinKV): each restore helps in proportion to the attention error it removes, whatever the span type."
  estimand: "Difference in excess cap share removed between the conclusion-span restore and the equal-byte recent-window restore."
  poc: "Qwen3-8B; 200 AIME/MATH-500 items whose compressed run hits the cap or diverges from FP16, under matched-byte KV2/3 and a progressive schedule. Four continuation arms from the divergence point: conclusion spans FP16 / recent window FP16 / random spans FP16 / no restore. Scorer: cap share, exact-loop share, accuracy, gold-present. Precision on 200 paired items is about ±0.07. Estimated 20-30 A100-h."
  win_kill: "A difference ≥ 0.15 (lower bound > 0) either way decides the account and sets the positional allocation of KV bytes for reasoning in the dense lane. If all restores act in proportion to attention error (|diff| < 0.05, correlation with attention error ≥ 0.7), the distortion account stands and the question closes with no metric change."
```

```searches
searches:
- {query: "arXiv:2610.39931 HTML: head decay split, PW window gain analysis, decay-based baseline, byte matching", where: "arXiv HTML (read to 100k of 121k chars)", hits: ["arXiv:2610.39931 Low-Bit GDN Recurrent-State Quantization"], open: "No per-decay breakdown of GGA bits or PW gain; no DAMP or slow-head baseline; single window m=8"}
- {query: "hybrid linear attention reasoning termination end of thinking recurrent state fast decay heads short-range sensitive quantization", where: "web / arXiv", hits: ["arXiv:2610.20503 ReaDy", "arXiv:2602.01198 A State-Transition Framework for Efficient LLM Reasoning"], open: "No study ties termination in hybrid reasoning to a head time-constant class"}
refs:
- {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", url: "https://arxiv.org/html/2610.39931", checked: "2026-12-09"}
- {id: "arXiv:2610.20503", title: "ReaDy: Recurrent States as Dynamic Context for Speculative Drafting in Hybrid Linear Attention Large Language Models", url: "https://arxiv.org/pdf/2610.20503", checked: "2026-12-09"}
papers:
- {id: "arXiv:2610.39931", date: "2026-10", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", result: "GGA@44 50.92/67.26% → 69.83/78.63% with PW-S8 (m=8 FP8 write queue, +1.03 b/v per head) on Qwen3.5-4B/9B; @44+PW costs 5.78-5.79 b/v vs @55 5.68", assumption: "Heads ranked by adjoint sensitivity; GGA drops STEP's lifetime weight; queues reserved on all heads", endpoint: "Seven-task macro accuracy and mean generation length", open: "No decay split of bits or PW gain; no slow-head (DAMP) baseline; one window length", contradicts: "arXiv:2611.01864 / arXiv:2610.29545 (slow-head protection), implicitly"}
```

**Evidence I could not verify:**
- I read the GGA paper's HTML only to 100k of 121k characters. A per-head analysis could sit in the unread tail.
- For LoReS and PACE I saw only abstracts. Either may contain a per-decay ablation that already answers gap 1.
- The Qwen3.5 head ranking by A_log / dt_bias is assumed, not checked.
- E-0067 has no audit status in `observations.md`, and E-0064 is on HOLD.
- The GPU-hour figures are my estimates, not measurements.

Sources:
- [arXiv:2610.39931 (HTML)](https://arxiv.org/html/2610.39931)
- [arXiv:2610.20503 ReaDy](https://arxiv.org/pdf/2610.20503)
- [arXiv:2602.01198](https://arxiv.org/html/2602.01198v1)
- [arXiv:2604.21454](https://arxiv.org/html/2604.21454v1)
- [arXiv:2507.16577](https://arxiv.org/pdf/2507.16577)
- [arXiv:2606.20097 HydraHead](https://arxiv.org/pdf/2606.20097)

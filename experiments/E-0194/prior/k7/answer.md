# Codex: GO
```text
VERDICT: GO — Selective recurrent forgetting already shortens reasoning, but whether switching it off at </think> preserves required answer structure while retaining those savings remains unmeasured; size unknown.

The proposed intervention selects recurrent heads, multiplies their old state by 0.95 per thinking write, and removes that extra decay starting at the closing token. Its two behavioral predictions are fewer redundant checks and fewer malformed answers than continuous forgetting. The added decay has a 13.5-write half-life. Removing it cannot restore information already lost.

Closest evidence

Hong & Jang, Beyond Loop Escape (Dec 2026)
https://arxiv.org/html/2612.19633v1
§II: “Only tokens before the end-of-thinking marker are scanned.” This boundary governs loop detection. Their four-head weight edit persists. §VI-B reduces short-loop formation from 48% to 16%. §VI-E implicates reduced head-output magnitude, challenging a purely memory-based explanation.

Qin & Shao, Cannot Forget, Cannot Stop (Dec 2026)
https://arxiv.org/html/2612.29580v1
Appendix E, Table 16: “fp32, slowest 10% shortened | 30.2 | −10.7 | [−13.3, −8.2] | 65.8 | +7.5 | [5.1, 9.8] | 0.87”
Qwen3.5-9B already saves 13% of tokens and gains 7.5 accuracy points. No answer-phase switch or separate structural evaluation.

Mia & Amini, Forget Faster, Think Shorter (Nov 2026)
https://arxiv.org/html/2611.40077v1
§4.3: “The edit shortened thinking for all three models, by 11.7%, 17.2% and 18.6%”. Global checkpoint edit. Among finished 2B responses accuracy fell from 97.6% to 94.1%, leaving the cause unresolved.

Inside DeltaNet Hybrids (Dec 2026, unreviewed)
https://github.com/Jeevash23/inside-deltanet-hybrids
README, finding 3: “Within the layer that matters most, one or two heads carry it.” Shortening recurrent memory disrupts punctuation conventions. This establishes a plausible formatting risk on prose.

What Attention Recalls and Recurrence Controls (Sep 2026)
https://arxiv.org/html/2609.04434v1
Table 1: “Lang. follow | 0.97 | 0.70 | 0.01”. Full, recurrent-only and KV-only Qwen3.5-4B respectively. Split-prefill establishes instruction dependence without testing reasoning-time decay.

Decision

Hybrid-model operators already have effective static interventions. First compare Hong–Jang Horizon, Qin–Shao slow-head shortening, unchanged generation, and identical 0.95 decay with and without the switch. Branch identical prefixes at </think>. Measure schema compliance, answer correctness, semantic rechecking, total tokens and peak KV bytes. Recurrent tensor allocation itself stays fixed. A negligible structural benefit would justify stopping.

File IDs (listing only unless discussed above or marked opened)

github:Jeevash23/inside-deltanet-hybrids | part | imposed decay and formatting dependence
arXiv:2611.40077 | part | continuous global forgetting
arXiv:2612.29580 | part | selected-head shortening
arXiv:2609.04434 | part | recurrence carries response policy
2026.findings-emnlp.2061 | part | same split-prefill study
arXiv:2609.03633 | part | opened, biases injected exit-token attention during answering
arXiv:2611.12127 | part | opened, repairs rounding-induced excess thinking
arXiv:2611.21946 | part | detects costly continued reasoning
arXiv:2610.19934 | part | restores stopping after pruning
arXiv:2606.00206 | part | correct answers precede further reasoning
arXiv:2612.12491 | part | anticipates completion through answer probes
arXiv:2612.12635 | part | imposes thinking budgets
arXiv:2611.37751 | part | protects termination-sensitive experts
arXiv:2604.10044 | part | removes repetitive KV spans
arXiv:2601.05693 | part | identifies semantic reasoning loops
arXiv:2512.12895 | part | distinguishes loop mechanisms
arXiv:2609.38802 | part | suppresses repetition through residual coordinates
arXiv:2606.02011 | part | rescues low-bit loops
arXiv:2606.02011v2 | part | same recovery study
arXiv:2510.08525 | part | selects full-history attention heads
arXiv:2510.01290 | part | thought-dependent KV precision
arXiv:2512.07993 | part | skips redundant sentence KV
arXiv:2610.20641 | part | compresses completed reasoning blocks
arXiv:2608.30386 | different | decay guides checkpoint storage
arXiv:2608.27513 | different | decay guides state precision
arXiv:2612.12939 | different | memory horizon guides channel pruning
arXiv:2605.22791 | part | separates erasure and writing
arXiv:2605.22791v2 | part | same architectural mechanism
arXiv:2609.33477 | different | forgetting enables prefix replay
arXiv:2609.33093 | different | recall localization
arXiv:2612.21548 | different | trains recurrent retrieval
arXiv:2612.20573 | different | isolates recurrent recall
arXiv:2612.01267 | different | characterizes hybrid layer roles
rStation:kv_cache_pareto_frontier/6 | part | measures answer-opening format sensitivity

All five closest sources opened. No inaccessible source was used as full-text evidence.
```

# Claude: GO
```
VERDICT: GO — the published uniform decay edit (κ=2, every head, every token) costs finished-answer accuracy on Qwen3.5-2B: 97.8→95.0 % on MATH-Dev and 95.5→89.7 % on GSM8K (arXiv:2611.40077 App. B). Nobody has measured how much of that comes from forgetting during the answer phase, or whether editing only selected heads avoids it: size unknown, and that is the first measurement.

Closest works
- arXiv:2611.40077 "Forget Faster, Think Shorter" (2026-11, full HTML opened). §3: "For every recurrent head in every recurrent layer we set" g←g^κ, as a static checkpoint edit. The same step as the plan: forget faster so thinking ends earlier. Held-out MATH-500 thinking falls 11.7–18.6 %; budget hits on 4B AIME fall 46.7→21.7 % (Table 1). It differs at the steps "only inside thinking" and "selected heads". Limitations: "edits restricted to some layers … would test which part of the change matters" (not run). §4.2: answer tokens "fell by similar amounts". App. B: re-check phrase density "barely changed". So the published edit does not cut re-checking; it shortens the whole trace. No answer-format analysis.
- arXiv:2612.29580 "Cannot Forget, Cannot Stop" (2026-12, abstract only; detail from near.md). The slowest-decay heads stall under bf16, and keeping the slowest 10 % in fp32 removes 88 % of excess budget hits. This shares the head-selection idea (slow heads drive non-stopping), but its remedy is precision, not added decay.
- github:Jeevash23/inside-deltanet-hybrids (README only). An imposed half-life of 16 tokens recovers 0.82–0.95 of the cost of wiping memory, on next-token loss only. It shares the imposed decay; it has no reasoning, no phases and no heads.

Ids from the files
- arXiv:2611.40077: same core (decay shortens thinking); part on phase gating and head selection
- arXiv:2612.29580: part (head selection by decay; fix = precision)
- github:Jeevash23: part (imposed decay; no generation)
- arXiv:2611.12127: different (bf16 state lengthens thinking; fix = stochastic rounding)
- arXiv:2609.03633: different (attention at the </think> boundary; abstract only)
- arXiv:2605.22791 (Gated DeltaNet-2): different (trained erase gate)
- arXiv:2609.04098: different (forgetting as a qualitative reason 4-bit works)
- arXiv:2608.27513 (DAMP), arXiv:2608.30386 (DASC): different (decay sets precision or compression)
- arXiv:2610.19934, arXiv:2606.00206, arXiv:2612.12635, arXiv:2611.37751 (RTAQ): different (stopping fixed by steering, marker penalty, forced terminator, expert bits)
- arXiv:2611.21946: different (measures harm from continuing after a correct stopped answer)
- arXiv:2606.26472 (EpiKV), sglang#51531: different

Is the need real
Partly. Qwen3.5 users hitting thinking budgets can apply κ=2 today with no retraining. At 4B and 9B, finished accuracy stays within 1 pp, so a gated variant has little room there. The measured loss sits in the 2B model. The goal is memory allocation, and this method only saves memory indirectly, through shorter traces (fewer KV rows). It does not allocate bytes. It also does not target re-checking: the paper found re-check density unchanged.

What a plan must compare with
Uniform κ=2 (arXiv:2611.40077), on the same 34K budget. Report finished accuracy, budget hits and format failures on 2B GSM8K and MATH-Dev. Include a head-matched random control and a "slowest 10 % heads only" arm. Note that a fixed 0.95 multiplier per write is not the same as g^κ: matching their strength needs a sweep.

Seen only in a listing: ReBalance (2603.12372), CREST (2512.24574), SEAL (2504.07986), STARS (2601.22484), all steering methods; I did not check whether any switches off at </think>.
```

Sources:
- [arXiv:2611.40077 (abs)](https://arxiv.org/abs/2611.40077), [HTML](https://arxiv.org/html/2611.40077v1)
- [arXiv:2612.29580](https://arxiv.org/abs/2612.29580)
- [Jeevash23/inside-deltanet-hybrids](https://github.com/Jeevash23/inside-deltanet-hybrids)
- [ReBalance 2603.12372](https://arxiv.org/html/2603.12372), [CREST 2512.24574](https://arxiv.org/html/2512.24574v2), [SEAL 2504.07986](https://arxiv.org/html/2504.07986v2), [STARS 2601.22484](https://arxiv.org/pdf/2601.22484), [2609.03633](https://arxiv.org/pdf/2609.03633)


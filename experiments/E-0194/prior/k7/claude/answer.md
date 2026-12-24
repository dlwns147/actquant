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

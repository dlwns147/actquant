I reviewed K3, the only candidate in this batch. Verdict: **PARK, class moderate.** The question is real, but one cheap fact about its premise has to come before the 10 GPU-h allocation run.

## K3: stopping-decision sensitivity vs GGA for hybrid W/KV/state allocation

**Case against.**

1. **The published nearest work already covers the core idea.**
   - RTAQ (arXiv:2611.37751, §3.2) does termination-aware bit allocation. It finds the components active at the positions just before `</think>`, protects them, and fills the rest of the budget by knapsack on Fisher scores.
   - RTAQ §5.2 / Fig. 5b already shows that Hessian, output-error and NLL scores put those components near the middle of the ranking. Even Fisher leaves 39% of them outside its top 10%.
   - So the general claim "termination sensitivity is not total sensitivity" is already shown, for MoE experts.
   - What K3 adds: a score taken from the drop in log p(`</think>`) rather than from routing, which makes it usable on dense W groups, attention-layer KV and GDN state, where there is no routing signal; and a test against GGA's whole-sequence gradient.
   - That is a real transfer to new components, not a new mechanism. Structurally it is GGA's gradient restricted to a few chosen positions.

2. **The premise is contested on the same kind of model.**
   - arXiv:2612.11997 (dense Qwen3-4B, thinking mode, RTN/GPTQ-W3 and Wanda) reports: "Forcing an answer recovers a median of 20% of the loss, so the failure is not mainly one of stopping." Most traces that never finish are loops.
   - Our own records point the same way. In E-0063/E-0064 dev, weyl644 failed by low-entropy loops (37/40). RTN/ef62 failures ran out the budget with the thinking still open, at higher entropy and lower margin. W3 loops (E-0066).
   - "The trace never closes" is not the same as "the stop decision is suppressed where BF16 would have stopped." A trace that looped or wandered off never reaches a state like BF16's stopping position.
   - A score teacher-forced on BF16 traces only measures the local decision given a correct prefix. It does capture state/KV error built up along that prefix, but not the drift caused by feeding back the model's own outputs, which may be what actually fails.
   - Moving from rollouts to teacher forcing answers PI-5's cost objection, not this one.

3. **E-0050 showed GGA's gradient already handles cap failures.** There, 40 of the 44 items DIR lost became length-cap failures, and GGA won (−0.14 for DIR). GGA's whole-sequence gradient already includes the `</think>` positions. Its prediction here is the rival's: the two rankings mostly agree.

4. **The test may not decide.**
   - The score comes from about 64 stopping positions; GGA uses 65k tokens. Noise alone can push rho below 0.8, which blocks the kill and leaves the result in hold. No split-half reliability is planned.
   - A +4 pt gain with lower 95% > 0 on 300 paired items needs about 5 pts if ~20% of items are discordant.

**Not a tweak.** Choosing the stopping positions follows from a published failure (RTAQ) and our own failure census. The GGA-gradient comparison changes only which positions are weighted, so it isolates the mechanism. E-0068's uniform AWQ+KIVI+GGA+PW is the strongest comparator we have.

**If it wins:** In hybrid reasoning models, bits should go where the end-of-thinking decision is sensitive, not where whole-sequence loss is. This extends RTAQ's MoE finding to dense weights, KV and recurrent state. That is moderate, not strong: RTAQ owns the idea.

**If it loses:** That would support arXiv:2612.11997's "not mainly stopping" on hybrids, which is useful but a minor result.

**Missing fact (settle before the allocation run).** Across the arms we have already run (E-0067's six state codecs, E-0066 KV2/S8, the E-0068 ladder), does teacher-forced Δlog p(`</think>`) at BF16 stopping positions predict each arm's rate of hitting the length cap better than the whole-trace NLL change does? This costs about 1 GPU-h: 64 BF16 traces × ~10 arms, one forward pass each, with no new rollouts. It also measures the score's split-half reliability.
- **If the stop score adds rank information beyond NLL** (partial rho over the arms, with split-half r ≥ 0.7): run K3 as written.
- **If it adds nothing,** or the score is unreliable from 64 positions: REJECT as "accumulation". Termination failure is then a symptom, and the 10 GPU-h run is not needed.

```gate
gate:
- {id: "K3", verdict: PARK, class: moderate, pattern: "", parent: "", searched: "2026-12-09; 'quantization reasoning model fails to terminate end-of-thinking token sensitivity bit allocation dense', 'termination-aware mixed-precision quantization </think> token loss calibration reasoning LLM 2026'; opened arXiv:2611.37751 §3.2/§5.2, arXiv:2612.11997, arXiv:2606.00206, arXiv:2612.12635 abs; grep claims/outcomes/graveyard: terminat, stopping, cap_open_think, loop, RTAQ, GGA", nearest: "arXiv:2611.37751 RTAQ §3.2 (activation rate of experts at positions before </think>, BF16-generated traces, tau=0.8; protected at 3 b, rest by Fisher knapsack) and §5.2 Fig.5b (Hessian/output-error/NLL rank termination experts at medians 62-75; Fisher 39% outside top 10%); arXiv:2612.11997 (dense Qwen3-4B: forced answer recovers median 20% of loss, 'failure is not mainly one of stopping'; loops dominate non-termination); internal: E-0050/G-0165 (GGA beat DIR; 40/44 lost items were cap failures), E-0063/E-0064 dev (weyl644 37/40 loops; RTN/ef62 capped open thinking at high entropy), E-0066 (W3 loops), E-0067 (failures unfinished thinking), E-0068 running (comparator ladder)", shown: "RTAQ: in MoE, components that drive the end-of-thinking decision are missed by total-sensitivity scores, and protecting them preserves termination at 2 b. 2612.11997: on dense Qwen3-4B, compression failure is mostly loops / dilation, not a suppressed stop. Internally: GGA's whole-sequence gradient already beat an alternative score on cap failures (E-0050).", open: "Whether a teacher-forced, position-restricted gradient score (drop in log p(</think>) at BF16 stopping positions) ranks dense W groups, attention KV and GDN state heads differently from GGA's whole-sequence gradient in a hybrid, and whether its equal-memory pick lowers cap rate and raises accuracy on Qwen3.5-4B at 16K; no published work scores KV or recurrent state by termination sensitivity", reason: "A real transfer of RTAQ to non-routed components, with the right isolating comparator (same gradient, positions differ only). But the premise is contested: on dense Qwen3-4B (2612.11997) and in our own dev traces, failures that never close are often loops or wandering, so the trace never reaches a BF16-like stopping state, and a score teacher-forced on BF16 prefixes may measure a symptom. 64 positions risk a noisy score that blocks the kill (rho<0.8 from noise alone). Settle at arm level first. missing: (fact) whether teacher-forced stop-score drop predicts cap rate across already-run arms (E-0067 six codecs, E-0066 KV2/S8, E-0068 ladder) beyond whole-trace NLL change, with split-half reliability >= 0.7; (cheapest) 64 BF16 traces x ~10 existing arms, one forward pass each, ~1 GPU-h, no rollouts; (decisions) adds rank information beyond NLL -> run K3 as written; adds nothing or unreliable -> REJECT as accumulation, termination is a symptom.", contribution: "In hybrid reasoning models, bits for weights, KV cache and recurrent state should be allocated by the sensitivity of the end-of-thinking decision rather than whole-sequence loss: a teacher-forced stop score beats GGA's gradient at equal peak memory, extending RTAQ's MoE finding to dense and recurrent components."}
```

Sources:
- [RTAQ, arXiv:2611.37751](https://arxiv.org/abs/2611.37751)
- [How Compression Breaks Long Chain-of-Thought, arXiv:2612.11997](https://arxiv.org/html/2612.11997)
- [Quantized Reasoning Models Think They Need to Think Longer, arXiv:2606.00206](https://arxiv.org/html/2606.00206v1)
- [Quantized Models That Think Too Long, arXiv:2612.12635](https://arxiv.org/abs/2612.12635)

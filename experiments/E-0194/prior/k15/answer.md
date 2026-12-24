# Codex: STOP
```text
VERDICT: STOP — Both the retention-based allocation and the conditional deadline intervention are published. Their combination requires no new memory-allocation decision.

What the method does
1. Estimate how long recurrent-state quantization errors survive.
2. Assign precision under a memory budget and freeze that assignment throughout generation.
3. Count reasoning tokens and observe whether the thinking terminator has appeared.
4. At the deadline, force the missing terminator and resume ordinary answer decoding.

Closest full texts

DAMP (August 2026)
https://arxiv.org/html/2608.27513
§5.1, Eq. 15 weights quantization error by future squared decay. “The selected indices are determined independently for each layer and head and remain fixed throughout inference.”
Exactly steps 1–2. Table 1 reports 83.82 versus FP32’s 85.46 on AIME 2026 at 9.9 bits. No conditional deadline intervention.

Think-Budget (December 2026)
https://arxiv.org/html/2612.12635
§4.1, Eq. 6. “Once B such tokens have been generated and the model is still in the reasoning phase, the next token is forced to be the terminator”.
Exactly steps 3–4. Table 3 reports 161/198 correct with No-Rep alone versus 173/198 with Think-Budget added on W4A4 GPQA. Recurrent precision was not allocated.

Cannot Forget, Cannot Stop (December 2026)
https://arxiv.org/html/2612.29580
Table 1. “Keeping the slowest 10% in fp32 removes most of the degradation”. Excess budget hits fall from 21.4 to 2.6 percentage points on Qwen3.5-9B. Directly connects retention-sensitive allocation to termination without forcing.

GGA+PW (October 2026)
https://arxiv.org/html/2610.39931
§4.2.3. “deployment directly uses the frozen pivot set and bit-width table, without backpropagation.” Future-loss sensitivity replaces decay alone. Recent writes receive separate storage.

</think> Doesn’t Stop Reasoning (September 2026)
https://arxiv.org/html/2609.03633
Table 1, EoT regeneration rates. “QwQ-32B | DEER | 40.4 | 57.5 | 50.0 | 9.6 | 12.1 | 33.9”
Forced delimiters can fail behaviorally. The average is 33.9% in this setting. Exit-token attention biasing addresses that failure.

Filed candidates (arXiv IDs, * means listing/notes only)

2608.27513 | part | Exact fixed retention allocation, steps 1–2.
2612.12635 | part | Exact conditional forcing, steps 3–4.
2612.29580 | part | Protects slow heads to restore termination.
2610.39931 | part | Frozen loss-sensitive head allocation.
2609.03633 | part | Tests whether step 4 actually works.
2609.38169* | part | Error-persistence-weighted head allocation.
2609.30950* | part | Readout-weighted recurrent error propagation.
2611.12127* | part | State rounding changes termination, stochastic repair.
2612.11997* | part | Forced answers after compression-induced nontermination.
2612.12491* | part | Adaptive answer probes replace fixed deadline.
2611.37751* | part | Protects termination-sensitive expert weights.
2611.40077* | part | Alters decay itself to shorten reasoning.
2611.07552* | part | Fixed heterogeneous state ranks.
2610.36617* | part | Spectral state-rank allocation.
2612.12939* | part | Memory-length-aware state pruning.
2608.30386* | part | Decay-aware checkpoint compression.
2610.15709* | different | Preserves writes through rounding and bypass.
2611.38968* | different | Uniform state precision with error feedback.
2611.01864* | different | Rounding-error accumulation and scaling.
2610.15139* | different | Scale-state feedback.
NeurIPS2026-LCFM-173810* | different | Same scale-state mechanism.
2610.29545* | different | Periodic state encoding.
2609.39185* | different | Dithering changes rounding.
2609.04490* | different | Feedback repairs recurrent writeback.
2612.02307* | different | Shared state basis and adaptive residual.
2607.11317* | different | Statistical alarm replaces deadline.
2606.00206* | different | Penalizes hesitation tokens.
2609.39801* | different | Static token-logit penalties.
2610.19934* | different | Steering restores termination after pruning.
2605.05561* | different | Adaptive control of premature stopping.
2611.21946* | part | Measures correctness after early stopping.
2606.25519* | different | Quantization-induced token inflation diagnosis.

Practical decision

The need is real for hybrid-model serving operators. DAMP supplies packed state storage. vLLM already exposes thinking_token_budget:
https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/user_guide/thinking_budget/

The strongest comparison is DAMP plus Think-Budget, alongside GGA+PW plus the identical deadline at matched resident bytes. Include stochastic rounding and natural termination controls.

I found no joint evaluation. Its incremental accuracy benefit is unknown. That warrants a deployment ablation, but the proposed method adds no theory connecting the deadline to which bits receive memory. A genuinely open allocation question is whether the deadline changes the optimal precision assignment.

All five cited research full texts opened.
```

# Claude: STOP
I'd call this STOP: forcing `</think>` at a deadline is already published, and two papers measure what it buys. I opened the method sections of s1 and Think-Budget; for 2612.11997 and 2612.29580 I read only the abstracts.

```
VERDICT: STOP
Forcing the end-of-thinking token at a deadline is published (s1 budget forcing; Think-Budget 2612.12635). How much it recovers is also measured: a forced answer recovers a median 20% of the accuracy lost to compression (2612.11997). Adding "one fixed state allocation" brings no new allocation idea, so this is the baseline any allocation must beat, not a contribution to the goal (new memory-allocation methods).

Closest works
- s1, arXiv:2501.19393 (2025-01), §3.1 (full text opened): "we enforce a maximum token count by simply appending the end-of-thinking token delimiter", optionally followed by "Final Answer:". Shares the deadline step exactly. Differs: no quantized memory.
- Think-Budget, arXiv:2612.12635 (2026-12), §4.1 Eq. 6 and §5.1 (HTML opened): "if in_thinking and n_thinking >= B:" forces the terminator; "Adding Think-Budget reduces the truncation count from nine to two". Thinking length −24–43%, accuracy equal or better. Shares the forced-terminator step and the cause (quantization lowers the chance of choosing the terminator). Differs: W4A4 weight/activation quantization, no recurrent state.
- arXiv:2612.11997 (2026-12), abstract only: "Forcing an answer recovers a median of 20% of the loss, so the failure is not mainly one of stopping"; a loop detector matches forcing with 29–64% fewer tokens. This is the measured size of what is still lost after forcing: about 80% of the lost accuracy. Differs: weight compression only.
- arXiv:2612.29580 (2026-12), abstract only: a bf16 recurrent state raises token-limit hits in all 10 hybrids, with accuracy −9.2 to −20 points. Moving the slowest heads to fp32 removes 88% of the excess hits (near.md note). Shares the hybrid-state cause. Differs: 16-bit state, and it fixes the cause instead of forcing a stop.

Ids from the files
2612.12635 same (deadline step) | 2501.19393 same (not on file) | 2612.11997 part (measures forcing gain) | 2612.29580 part (state → cap hits) | 2611.12127 part (bf16 state → longer thinking) | 2611.38968 part (uniform low-bit state on GSM8K) | 2606.02011 part (loop rescue under weight quantization, not opened) | 2610.19934 part (non-termination under pruning, abstract) | 2609.03633 part (injected </think> fails to start a clean answer, abstract) | 2611.37751 part (termination-aware weight allocation) | 2605.05561 part (cap-time premature stops) | 2607.11317 part (monitor plus intervention) | 2604.12374 part (fp16 SSM cache raises verbosity, snippet) | 2611.21946 part (stopped-answer correctness) | 2610.15709 different (codec) | 2612.07603 different (state slots) | 2611.14418 different (weight escalation)

Is the need real?
Yes. Hybrid reasoning models with compressed state hit caps more often (2612.29580, 2611.12127, 2611.38968). Practitioners already cap thinking and force an answer: s1, Think-Budget, and the thinking-budget setting in standard serving (s1 and Think-Budget opened; serving practice not checked). The published answer settles what they would do: forcing is cheap and already used. It recovers a minority of the loss, and the rest needs the state precision fixed (88% of excess hits removed by fp32 on the slowest heads).

Strongest comparison for a plan
A fixed allocation (GGA+PW or uniform 4–6-bit state with error feedback, 2611.38968) plus Think-Budget forcing at the same token deadline. Alongside it, the slowest-heads-in-high-precision fix (2612.29580) at matched packed peak memory. Any new allocation must beat "fixed allocation + forced stop" in accuracy at equal bytes and equal deadline.

Seen only as a listing or abstract: 2612.11997, 2612.29580, 2606.02011, 2610.19934, 2609.03633, 2604.12374, 2611.12127. Not opened: s1 text beyond about 100K characters.
```

Sources:
- [s1, arXiv:2501.19393](https://arxiv.org/html/2501.19393)
- [Think-Budget, arXiv:2612.12635](https://arxiv.org/html/2612.12635)
- [arXiv:2612.11997](https://arxiv.org/abs/2612.11997)
- [arXiv:2612.29580](https://arxiv.org/abs/2612.29580)
- [arXiv:2611.38968](https://arxiv.org/pdf/2611.38968)
- [arXiv:2611.12127](https://arxiv.org/pdf/2611.12127)
- [arXiv:2606.02011](https://arxiv.org/html/2606.02011)


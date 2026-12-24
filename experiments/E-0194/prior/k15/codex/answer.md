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
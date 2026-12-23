```
VERDICT: STOP
Both operations are published, including selective recurrent decay during generation with an engine that removes completed requests. Neither operation specifies a new rule for allocating memory among surviving sequences.

Steps
1. After each generation iteration, observe which sequences have finished.
2. Exclude those sequences from subsequent computation and release their running state.
3. During recurrent updates, consult the configured head selection and apply the decay intervention only there.

Closest works

Qin & Shao, Cannot Forget, Cannot Stop (December 2026)
https://arxiv.org/pdf/2612.29580
Appendix E, p.19: “Head masks confine bf16’s skipped decay steps either to the slowest 10% of heads (77 heads) or to the remaining 691 heads”.
Table 16 additionally tests directly shortening selected heads’ memory without rounding. Qwen3.5-9B uses 13% fewer tokens, gains 7.5 accuracy points and reduces budget hits by 10.7 points. Appendix A documents vLLM generation. This is the closest combined precedent.

Inside vLLM (September 2025)
https://vllm.ai/blog/2025-09-05-anatomy-of-vllm
Execute model, step 1: “prune finished requests from `input_batch`”. Implements steps 1–2 independently of the recurrent intervention.

Li et al., Run Exact, Rest Compressed (December 2026)
https://arxiv.org/pdf/2612.07603
Algorithm 1, line 8: “Finish r: insert its KV and latest snapshots into the radix tree as checkpoint units; free its running state”.
Explicit recurrent-state reclamation. Figure 1a shows 145 versus 43 concurrent requests at equal memory through checkpoint allocation.

Gao et al., BatchMaker (April 2018)
https://doi.org/10.1145/3190508.3190541
Decoder evaluation: “When the decoder outputs the <eos> symbol, it means the decoder has finished, and there will be not any more decoder steps.”
Cellular batching already handles variable-length recurrent decoding.

Mia & Amini, Forget Faster, Think Shorter (November 2026)
https://arxiv.org/pdf/2611.40077
Equation 4: “For every recurrent head in every recurrent layer we set”.
Changes decay globally, leaving head selection to the closer Qin & Shao intervention.

On-file IDs
arXiv:2612.29580 | same | Selective decay interventions in continuously batched generation.
github:Jeevash23/inside-deltanet-hybrids | part | Imposed forgetting half-lives, without completion scheduling.
arXiv:2611.40077 | part | Global decay modification.
arXiv:2612.07603 | part | Releases completed recurrent slots.
arXiv:2608.30386 | different | Decay informs checkpoint compression.
arXiv:2608.27513 | different | Decay determines precision allocation.
arXiv:2612.28739 | different | Allocates head ranks.
arXiv:2611.12127 | part | Recurrent rounding changes termination.
arXiv:2609.30950 | different | Models decay-dependent quantization error.
arXiv:2612.12939 | different | Memory length informs pruning.
arXiv:2611.26153 | different | Migrates active states.
arXiv:2612.14411 | different | Shares branch states.
arXiv:2612.22039 | part | Schedules admission and cache retention.

Access: IDs beyond the five closest works were assessed from supplied listings, except the opened GitHub README. No decisive full text failed to open.

Need and baseline
Hybrid-model serving operators genuinely need to reclaim scarce state slots. Compare against vLLM continuous batching with Qin & Shao’s selective decay, and StateTier for memory allocation. No incremental memory saving is established for the proposed combination. Changing decay alone leaves allocated state dimensions unchanged.
```
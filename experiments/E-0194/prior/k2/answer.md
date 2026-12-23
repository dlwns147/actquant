# Codex: STOP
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

# Claude: STOP
```
VERDICT: STOP
Both steps are already published or are standard practice. The method also frees no memory beyond what current engines already free.

Steps: (1) observe that a sequence has finished, (2) drop it from the active batch
and release its state slot, (3) apply state decay only to the heads that are
configured for decay.

Closest works:
- Orca, OSDI 2022-07 (usenix.org/conference/osdi22/presentation/yu, abstract
  only; the PDF would not decode). It names the problem: "requests that have
  finished earlier than other requests in a batch cannot return to the client".
  Its fix is "iteration-level scheduling ... run only a single iteration of the
  model on the batch", so the batch can change between iterations. This covers
  steps 1-2 for attention models. It differs only in that it has no recurrent
  state.
- SGLang hybrid post, PyTorch blog 2025-12 (full text). "HybridReqToTokenPool
  [binds] a Mamba state and a request so that the lifespan of requests and Mamba
  states are aligned". That is steps 1-2 for recurrent state, in production.
- LMSYS unified-memory post, 2026-11. "logical free is immediate". Fixed pool
  ratios cost measured throughput: "--mamba-full-memory-ratio 0.3 capped running
  requests at 24, where the default allows 51, and lost 14% of throughput". The
  remaining memory loss is about pool sizing, not about removing finished rows.
- LongMamba, ICLR 2025 (arXiv 2504.16053 HTML, §5.1-5.2). It changes the decay
  only on selected channels: "extend the receptive field only for the global
  channels while leaving the local channels untouched". That is step 3 at the
  channel level. It uses batch size 1 and reports no memory figures.
- Elucidating the Design Space of Decay in Linear Attention, arXiv 2509.05282
  (HTML). Per-head decay is the norm: RetNet, Mamba-2 and GDN each use one decay
  rate per head. It has no mixed decay/no-decay head arm; its "No-D" ablation
  covers the whole model.

Ids from the files:
- github:Jeevash23/inside-deltanet-hybrids: part (step 3, decay imposed on layers; nothing on batching)
- arXiv:2608.27513 DAMP: different (step 3 sets precision by decay, does not apply decay)
- arXiv:2608.30386 DASC: different (step 3 compresses resting checkpoints by decay)
- arXiv:2612.07603 Run Exact, Rest Compressed: part (step 2, per-request active and resting slots)
- arXiv:2612.22039 When to Remember: part (step 2, admission and retention scheduling)
- arXiv:2612.16206 CoRE: different (cross-request prefix residency)
- arXiv:2612.18060 Downshift: different (KV precision reclaim)
- arXiv:2609.30950 Gramian weights: different (decay used to weight error)
- arXiv:2609.39185 dither: different (no-decay theory)

Is the need real? Yes, runtime memory for batched recurrent decoding is a real
problem. vLLM V1 and SGLang already meet steps 1-2 by default: a finished
request's state slot goes back to the pool. Recurrent state is a fixed size per
request, so decaying some heads does not shrink it. Step 3 changes model
behaviour without lowering resident bytes. Nobody has measured a memory gain
from step 3, and by construction there is none to find. The remaining open loss
is pool ratio and stranding (14-20% throughput, LMSYS), and this method does not
target it.

Strongest existing practice to compare with: SGLang or vLLM V1 continuous
batching with per-request Mamba/GDN slots and an elastic or unified memory pool.
For step 3, compare with LongMamba-style selective decay and the model's own
trained per-head gates.

Seen only in a listing or search snippet: the vLLM mamba_utils docs, the
Megatron mamba_slot_allocator docs, the Orca full text (PDF would not decode),
and the Semantic Scholar page (403).
```

Sources:
- [Orca, OSDI'22](https://www.usenix.org/conference/osdi22/presentation/yu)
- [Hybrid Models Meet SGLang](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/)
- [LMSYS unified memory](https://www.lmsys.org/blog/2026-11-11-unified-memory)
- [LongMamba](https://arxiv.org/html/2504.16053v1)
- [Elucidating the Design Space of Decay in Linear Attention](https://arxiv.org/html/2509.05282v1)
- [vLLM mamba_utils](https://docs.vllm.ai/en/stable/api/vllm/v1/worker/mamba_utils/)
- [Megatron mamba slot allocator](https://docs.nvidia.com/megatron-core/developer-guide/0.19.2/apidocs/core/core.inference.contexts.mamba_slot_allocator.html)


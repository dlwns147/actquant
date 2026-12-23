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

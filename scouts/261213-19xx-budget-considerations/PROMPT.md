You are a research peer. Read evidence.md (our measured results) and literature.md (recent papers on KV / recurrent-state compression and dynamic allocation). Use live web search for anything newer (2025-2026: dynamic / progressive KV quantization over generation time, budgeted KV eviction for reasoning, Mamba / GDN / linear-attention state quantization, hybrid-model memory allocation, serving under memory pressure).

Task: the problem is now fixed as "a given memory budget M; as output length grows, re-optimize KV and state to stay within M". List WHAT MUST BE CONSIDERED to make this a sound research problem and method, before proposing any method. Cover at least:
1. Problem definition: per-sequence vs pool budget; is t_final known; what is optimized (accuracy at cap, cap-hit rate, expected accuracy over the length distribution); what counts as "equal memory" (peak vs time-averaged, reserved slots, residual bf16 buffer, metadata).
2. Decision variables and irreversibility: which actions are one-way (state encode, KV bit drop, eviction) and which are recoverable; when decisions can be made; information available at decision time.
3. Error model: how KV-quant error vs state-quant error propagate over long generation (state error is recurrent and compounding?; KV error per token); why state compression hurts long outputs more in our data; what theory predicts the optimal order / schedule.
4. Baselines and the strongest published competitors that must be beaten at equal memory (name papers, arXiv ids).
5. Measurement pitfalls specific to our evidence (cap-hit losses, noise level ~0.02-0.03, long input insensitive, fake quant vs packed bytes).
6. Which open questions are already answered by evidence.md (do not re-ask them) and which remain; what is the smallest experiment that resolves each remaining one.
For each item say whether it is known (cite), measured by us (cite evidence.md), or open.

End with one fenced ```text block: a numbered checklist (<= 20 lines), each line "item | status known/measured/open | what to do".

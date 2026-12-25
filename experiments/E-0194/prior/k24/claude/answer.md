```
VERDICT: STOP
The core of this method is already published: choosing each layer's KV-cache precision once, before inference, from a memory budget, and keeping it fixed (PM-KVQ, MultiAlloc, KVTuner). The added rule, "spend leftover budget on the last N attention layers, with N worked out from the prompt length," is a narrower version of those searches. MultiAlloc (App. E.1) found that layer demand "is not determined solely by layer depth." Choosing per prompt is also done (MetaKV, KV-Kaizen). PM-KVQ adapts to the length actually used. Output length is still unknown before generation, so a fixed width still has to reserve for the maximum output.

Closest works
- PM-KVQ, arXiv 2505.18610v2 (2025-05, rev. 2026), full text opened. §3.4: "Before the inference process, we first profile the sensitivity of each transformer block... and solve the Integer Programming problem to set the proper Fbit for each transformer block." §3.1: the budget is "based on the maximum context length"; "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy." Shared: per-layer widths set before inference from a budget. Differs at "fixed throughout": PM-KVQ steps widths down 16→8→4→2 when memory fills, so it fits the actual length rather than the prompt length. It has no controlled block-vs-uniform ablation (Table 2: +0.84 AIME at a different batch size).
- MultiAlloc, arXiv 2610.18642 (2026-10), HTML opened. §1: "All allocation decisions are derived offline and applied as a static inference-time policy." App. E.1: "layer-wise precision demand is not determined solely by layer depth or model architecture." Table 1: beats PM-KVQ by 0.4–1.4 points at matched MB. Differs: no prompt-length input; dense models only.
- KV-Kaizen, arXiv 2609.37988 (2026-09), alphaXiv page only. The selector "runs once, before pre-fill... then stays fixed for generation" and picks a per-layer setting toward a bit budget from the prompt. Differs: needs fine-tuning.
- MetaKV, arXiv 2609.07966 (2026-09), abstract only. Picks one configuration per prompt from latency and peak-memory budgets.
- KVTuner, arXiv 2502.04420: seen only in a listing and the on-file note. Its chosen high-precision layers are 0–3, 7, 29 and 31, not a suffix.

Ids from the files
- arXiv:2505.18610v2 PM-KVQ: same (static budget allocation; differs only at the shrink step)
- arXiv:2502.04420 KVTuner: same (offline layer-wise search under a budget)
- arXiv:2609.07966 MetaKV: part (per-prompt choice at admission, no layer split)
- arXiv:2609.37988 KV-Kaizen: part (per-prompt per-layer, fine-tuned)
- arXiv:2610.25431 MOSAIC: part (layer budgets, eviction not precision)
- 2026.findings-acl.201 HqeKV: part (offline precision search)
- arXiv:2512.01953 KV Pareto: part (format chosen by context length and weight bits, not per layer)
- arXiv:2509.08315 EvolKV: different (eviction budgets)
- arXiv:2609.02029 HeadWiseKV: different (windows, not widths)
- arXiv:2603.08727 ARKV: different (online)
- arXiv:2611.29497 Gossamer: different (online)
- arXiv:2608.23599 Geodesia-KV: different (online page demotion)
- arXiv:2607.16892 Robust KV mgmt: part (the unknown-output-length step)
- arXiv:2605.06675 RateQuant: part (rate-distortion allocation)
- arXiv:2612.22714 DEFECT, arXiv:2610.19605 PN-Mix, arXiv:2511.18643 Kitty: different (within-layer)
- rStation:kv_cache_pareto_frontier/1: different (page upgrades)

Is the need real?
Yes. Serving engines must fit KV into a fixed budget. Today they size it for the maximum context with a uniform format (KIVI or FP8), or use an offline layer search (KVTuner, MultiAlloc). PM-KVQ shrinks widths as memory fills. None of the pages I opened measures how much accuracy a per-prompt-length layer count would gain over these, and the rule cannot know the output length, which is most of the cache in long reasoning.

Baseline a plan must beat
MultiAlloc or KVTuner layer allocation at matched peak bytes, plus PM-KVQ progressive shrinking as the length-adaptive comparison.

Not opened: the MultiAlloc PDF (binary only; the HTML worked). MetaKV and PM-KVQ abstract pages only; the PM-KVQ HTML full text opened.
```

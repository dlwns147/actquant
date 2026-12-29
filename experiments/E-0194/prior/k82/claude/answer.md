```
VERDICT: STOP
The core is already published. Unified paged pools for state and KV exist (StateTier, SGLang arena,
Jenga). Lowering precision during generation and handing freed blocks back to the allocator in place
is published for KV (Downshift). Doing it per state head is layout work. It loses no accuracy and
does not change any allocation decision or arm ranking.

Steps: (1) state and KV in one paged pool. (2) Generation lowers a head's width. (3) The narrower
code is written from the start of its allocation. (4) The freed tail goes back to KV pages.

Closest works:
- Downshift, arXiv 2612.18060 (2026-12), §3.2: "Discarding bytes, however, does not necessarily make
  memory available to the scheduler." Keeping each page's code together ("page-ordered", what step 3
  does) needs compaction first. They store bits in drop order: "when a demotion empties a block, the
  allocator can return it to the free block pool directly"; 0.15 ms p50 per demotion. Shares 2–4.
  Differs: KV only, nested INT8 code, no recurrent state.
- StateTier, arXiv 2612.07603 (2026-12), §4.1: "StateTier places all three kinds of state in one GPU
  buffer"; the "region boundaries follow demand". Shares 1 and a precision change (fp32 running,
  int8 resting). Differs at 2: no per-head width; handing bytes back to KV is not spelled out.
- SGLang unified memory blog (2026-11-11): "all state types share one arena … capacity dynamically
  follows demand". Slot sizes are fixed at startup from dtype. Shares 1; differs at 2.
- Jenga, arXiv 2503.18292: an LCM page allocator for attention plus Mamba. Shares 1. Seen only in
  the listing and search snippet.
- arXiv 2605.22416 (asymmetric paging for Mamba-Transformer): would not open (PDF unreadable).

Ids from the files:
- 2612.18060 Downshift | same at 2–4 (KV) | decided at step 3
- 2612.07603 StateTier | part | 1 same, 2 coarser
- 2611.38968 | different | decided at 1 (simulated, no pool)
- 2505.18610 PM-KVQ | different | decided at 1 (no pool, no state)
- 2609.02029 HeadWiseKV | part | decided at 2 (KV residency, state native)
- 2603.08727 ARKV | part | decided at 2–4 (BF16→FP8 demotion under a cap, KV only)
- 2608.23599 Geodesia-KV | part | decided at 2 (one-way page demotion, KV only)
- 2607.16184 PagedWeight | part | decided at 4 (weight precision traded for KV)
- 2612.17776 Premix, 2610.41508 HiState, 2611.40264 PrefixChain | different | decided at 1 (prefix checkpoints)
- rStation kv_cache_pareto_frontier/9 | different | decided at 1

Is the need real: yes for serving. Engines that serve hybrids (SGLang, vLLM via Jenga) already share
one pool. Today they keep a fixed state dtype and move whole slots or pages. Nobody shrinks a live
state head yet. But the change is lossless, so a researcher whose goal is novel allocation methods
would not decide anything differently. Under the project's own settings the cap is counted "by
ledger, not measured peak". At most this mechanism turns that ledger into a real peak. That is work
the project owes, not a contribution.

Strongest practice to compare with: Downshift's drop-ordered planes, with blocks freed in place. If
the state codec cannot be nested, the comparison is StateTier's elastic region, which moves by
whole-page copies.

Settings: question.md starts with "Method:", not "Settings:", so no per-setting verdict is asked.
One related point: Downshift measures quality next to the reclaim (within −1.4 to +0.3 points of FP8
exact match). Your "cap by ledger; peak owed" line is the setting this mechanism would settle.
```

Sources:
- [Downshift, arXiv 2612.18060](https://arxiv.org/html/2612.18060) (full text opened)
- [StateTier, arXiv 2612.07603](https://arxiv.org/html/2612.07603) (full text opened)
- [SGLang unified memory blog](https://www.lmsys.org/blog/2026-11-11-unified-memory) (opened)
- [Jenga, arXiv 2503.18292](https://arxiv.org/abs/2503.18292) (listing and snippet only)
- [Asymmetric Virtual Memory Paging, arXiv 2605.22416](https://arxiv.org/pdf/2605.22416) (would not open)
- [Joint KV/state quantization, arXiv 2611.38968](https://arxiv.org/html/2611.38968) (listing only)

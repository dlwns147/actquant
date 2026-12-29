# Codex: GO
```text
VERDICT: GO
Whether shrinking live recurrent heads in place yields more correctly completed answers under a measured joint memory cap than existing shared-pool serving with fixed state precision remains open. Size unknown.

The steps are (1) pool recurrent and KV pages, (2) lower individual running heads’ precision during decoding, (3) retain the compressed prefix in place, (4) immediately reuse released pages for growing KV.

Closest full texts

[Native Dual Pools](https://arxiv.org/pdf/2610.15755), 2026-10, Fig. 1. “S1 introduces recurrent-checkpoint member paging with a dedicated convolution page”. Establishes step 1. Table 1 uses 512-KiB pages, without live precision changes.

[StateTier](https://arxiv.org/pdf/2612.07603), 2026-12, Fig. 4. “Running states, resting checkpoints and KV share one byte buffer”. Compresses resting checkpoints while running states remain FP32. Elastic allocation alone improves throughput 21–31% over tuned running caps (§5).

[PagedWeight](https://arxiv.org/pdf/2607.16184), 2026-07, p. 6. “the released allocator headroom can be used by the KV blocks.” Already trades precision for KV capacity dynamically, using expert weights and CPU offload.

[Downshift](https://arxiv.org/pdf/2612.18060), 2026-12, Fig. 4. “emptied blocks return to the free pool without copying, in 0.15 ms at p50 per demotion”. Establishes physical reclamation through ordered bit planes within KV.

[GGA+PW](https://arxiv.org/pdf/2610.39931), 2026-10, appendix p. 18. “both the window length and the bit width of every head are frozen.” Supplies head allocation and the codec, leaving step 2 open.

Local IDs (* listing/notes only)

arXiv:2612.07603 | part | shared pool, resting compression
arXiv:2607.16184 | part | weight pages fund KV
arXiv:2612.18060 | part | KV demotion releases blocks
arXiv:2610.39931 | part | frozen head widths
arXiv:2611.38968 | part | joint simulated precision grid
arXiv:2505.18610v2 | part | progressive KV demotion
arXiv:2505.18610 | part | same KV method
arXiv:2611.07552* | part | calibrated head ranks
arXiv:2612.28739* | part | online basis, fixed ranks
arXiv:2610.36617* | part | spectral rank allocation
arXiv:2611.14246* | part | adaptive state factors
arXiv:2612.02307* | part | adaptive state residual
arXiv:2608.27513* | part | mixed state precision
arXiv:2609.38169* | part | state error allocation
arXiv:2609.30950* | part | simulated state compression
arXiv:2610.29545* | part | periodic state encoding
arXiv:2608.30386* | part | checkpoint compression
arXiv:2612.17776* | part | joint checkpoint residency
arXiv:2610.41508* | part | coordinated eviction
arXiv:2611.26153* | different | migration logs
arXiv:2612.22039* | different | admission scheduling
arXiv:2612.16206* | different | prefix routing
arXiv:2609.33536* | part | pressure-dependent KV fidelity
arXiv:2603.08727* | part | KV demotion and eviction
arXiv:2609.02029* | part | static KV windows
arXiv:2612.16243* | different | compiled KV eviction
arXiv:2610.02815* | part | online KV rank compression
arXiv:2610.25431* | part | layer cache budgets
arXiv:2610.18642* | part | KV precision allocation
arXiv:2605.08317* | part | eviction and quantization budgets
arXiv:2605.06675* | part | KV rate allocation
arXiv:2611.40077 | different | changes forgetting

Need and comparator

Hybrid serving operators already face this competition. Compare StateTier-style pooling plus frozen GGA+PW and progressive KV against identical demotion schedules using ordinary repacking. Measure reusable whole pages, transition peak, latency and natural-end accuracy. The allocator alone has substantial precedent.

Settings

Weights — [PM-KVQ](https://arxiv.org/pdf/2505.18610v2) §4 uses BF16. W4 interaction unknown.
Items — GGA p. 9 uses fixed lists, 2–5 samples. Completion-selection bias unknown.
Sampling inherited — GGA matches 1/.95/20. Engine unverified.
Cap — StateTier uses physical buffers. Ledger discrepancy unknown.
Exact window — PM-KVQ protects first and recent 128. Isolated effect unknown.
KV code — [KIVI](https://arxiv.org/pdf/2402.02750) Table 5, group 32→128 costs 3.48 GSM8K points.
State codec — GGA retains 32 FP16 heads. PW8 adds 18.91 points at 4B @4.
Inherited clip .5 and lambda .05 — unverified.
Forgetting — [κ=2](https://arxiv.org/pdf/2611.40077) reduces thinking 11.7–18.6%.
N — PM-KVQ uses 16→8→4→2. Table 4 equivalent versus direct shifting gains 26.25 points.
G — GGA versus STEP with PW gains 6.16 points.
S — [Joint](https://arxiv.org/pdf/2611.38968) §6 feedback costs 16 extra bits, lowers 4B grid loss 0.101 nats.
Metric — GGA permits 100K and repetition stopping. Effect unknown.

All five closest PDFs opened.
```

# Claude: STOP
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


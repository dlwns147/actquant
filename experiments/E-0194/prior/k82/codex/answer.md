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
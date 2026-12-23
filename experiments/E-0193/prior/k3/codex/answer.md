```text
VERDICT: GO — Midpoint decoding is published, but whether correcting two-grid rounding inflation while retaining nearest-rounded codes improves accuracy over existing progressive quantization at fixed memory remains unmeasured (size unknown).

Steps
1. As generation exhausts memory, reduce stored KV precision.
2. Determine which fine-grid levels map to each coarse code.
3. Either correct the readback scale using expected rounding inflation, retaining codes, or reconstruct each group at its midpoint.
4. Decide whether this changes the optimal allocation between recurrent state and growing KV.

Closest published work

[PM-KVQ](https://arxiv.org/pdf/2505.18610), July 2026 revision, §4.4.1: “quantization levels sharing the same upper b bits before the shift can have their mean values directly mapped to the lower bit-width representation”. This is the midpoint alternative for truncated codes. Table 4, DeepSeek-R1-Distill-LLaMA-8B, AIME24 pass@1, 4-bit KV: direct shift 12.08%, modified midpoint shift 28.75%, equivalent nearest requantization 38.33%. Midpoint lost 9.58 percentage points against their preferred method. They preserve the dynamic range for nearest-rounded codes.

[Downshift](https://arxiv.org/pdf/2612.18060), December 2026, §3.3: “fills a dropped plane with the midpoint of its quantization cell”. Nested codes permit actual memory reclamation, 0.15 ms median per demotion (Fig. 4). The initial encoding aligns the grids. No correction of independently rounded codes.

[KVarN](https://arxiv.org/pdf/2606.03458), June 2026, §3.3: “we iteratively normalize the column-wise and row-wise variance.” Addresses magnitude error before quantization.

[Quantized Keys Steal Attention](https://arxiv.org/html/2605.26266), May 2026, §4.2: “subtracting bᵢ from each cached attention score”. Analytic rounding-noise compensation targets softmax bias in video diffusion.

[Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/pdf/2611.38968), November 2026, p. 11: “the default setting is 4-bit KV with a 6-bit state and error feedback”. Qwen3.5-4B GSM8K scores .555 versus .600 BF16. Fixed simulated formats exclude feedback storage from cache accounting.

The need is real for memory-constrained reasoning and serving. First compare corrected versus unchanged PM-KVQ Equivalent Right Shift with identical codes, schedules and measured peak bytes. Include Downshift and fixed joint quantization with feedback charged. Measure paired task accuracy and reclamation latency before designing an allocator. Midpoint alone warrants stopping.

IDs († local listing only; PDF for 2605.26266 failed, HTML opened)
arXiv:2505.18610v2 | same | midpoint, §4.4.1
arXiv:2505.18610 | same | same paper, midpoint alternative
arXiv:2612.18060 | same | nested midpoint readback
arXiv:2606.03458 | part | variance normalization before encoding
arXiv:2605.26266 | part | expected score bias correction
arXiv:2611.38968 | part | joint fixed precision
arXiv:2610.11245 | part | variable prefix reads retain storage
arXiv:2608.23599 | part | page precision demotion
arXiv:2603.08727† | part | online BF16-to-FP8 demotion
arXiv:2612.14202† | part | mixed-precision serving
arXiv:2610.18642† | part | budget allocation
arXiv:2605.06675† | part | rate-distortion allocation
arXiv:2605.08317† | part | allocation with eviction
arXiv:2611.10096† | part | coordinated precision allocation
arXiv:2510.01290† | part | thought-dependent precision
arXiv:2611.29497† | part | constant-budget compression
arXiv:2610.05685† | part | decode-time byte tradeoff
arXiv:2609.07966† | different | admission-time selection
arXiv:2605.08114† | part | statistical quantization error
arXiv:2605.03562† | different | residual logit correction
arXiv:2607.16248† | different | attention distribution restoration
arXiv:2612.04275† | different | scale-sharing groups
arXiv:2612.03029† | different | affine offset before encoding
arXiv:2610.16020† | part | inherited error compensation
arXiv:2609.26425† | part | weighted centroid reconstruction
arXiv:2611.30720† | different | historical cache restoration
arXiv:2608.14191† | part | transform quantization noise model
arXiv:2607.16184† | different | weight precision reclamation
arXiv:2609.38166† | part | periodic state requantization
arXiv:2610.29545† | part | buffered state re-encoding
arXiv:2610.15139† | different | recurrent scale feedback
arXiv:2610.15709† | different | recurrent write preservation
zenodo:23137174† | different | stochastic cache readback
```

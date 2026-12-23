# Codex: GO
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

# Claude: STOP
I read the three local files and opened the full text of PM-KVQ (arXiv HTML v1) and Downshift (arXiv HTML v2). Both of your conversion rules turn out to be published already, and both have been measured.

```
VERDICT: STOP
Both conversion rules are published ablations. PM-KVQ Table 3 (AIME-24, R1-Distill-Llama-8B, 4-4 bits) gives:
keep the shifted codes and inflate the scale by (2^b+1), 12.08 pass@1; decode at the mean of the merged
levels, 28.75; re-round to nearest ("Equivalent Right Shift"), 38.33; BF16, 44.17.
The rule the person needs is settled: re-round, or encode on a nested grid from the start.

Closest works
1. PM-KVQ, arXiv 2505.18610 (May 2025, ICLR 2026; v2 Jul 2026 not opened), https://arxiv.org/html/2505.18610v1
   §3.1: the cache starts at 16 bit. "Once the memory budget is fully utilized, we apply a bit-width
   shrinking strategy", stepping 16→8→4→2.
   §4.3.1 "Direct Right Shift": keep the high b bits, Sb=(2^b+1)S2b. This is your scale-inflation rule.
   "Modified Right Shift": "levels sharing the same upper b bits ... have their mean values directly
   mapped", Zb=Z2b+½(Sb−S2b). This is your midpoint rule.
   Shares: the trigger (a fixed budget as tokens grow) and both decoders.
   Differs: dense transformers only, no recurrent state; one model, AIME only.
2. Downshift, arXiv 2612.18060 (Dec 2026), https://arxiv.org/html/2612.18060v2
   §3.2: an 8-bit code c8=rint(16(x−z)/s+7.5). "At demotion time, the prefix of the original code is kept."
   §3.3: the kernel "fills a dropped plane with the midpoint of its quantization cell".
   Table 6 (App. B): the INT4 and K4V2 levels are within about 3–4-point intervals of BF16 on 4 models.
   Shares: midpoint decoding and in-place demotion during live serving.
   Differs: the grid is nested by design (offset +7.5), it has no direct-INT4 comparison row, and it has
   no hybrid or recurrent state.
3. Matryoshka Quantization, arXiv 2502.06786 (Feb 2025): shared top bits for int8/4/2, weights only.
   Seen only in a search listing.

Ids from the files
2505.18610 / 2505.18610v2 PM-KVQ | same | the conversion step (Table 3)
2612.18060 Downshift | same (midpoint rule) | the decode step (§3.3)
2609.33536 ElasticKV | part | lowers KV fidelity under pressure; rule not read
2603.08727 ARKV | part | demotes BF16→FP8 under a cap; uses an FP8 cast, not a code conversion
2608.23599 Geodesia-KV | part | one-way page demotion; conversion rule not read
2611.29497 Gossamer | part | quantize action under a constant budget
2609.38166 LeapQuant | part | re-quantizes the state every 16 tokens; not the KV conversion
2610.15139 / NeurIPS2026:173810 When Dynamic Scaling Fails | different | the scale is re-estimated from the state, not converted between grids
2609.07966 MetaKV | different | picks one configuration at admission
2607.16184 PagedWeight | different | re-quantizes weights, not KV

Is the need real?
Yes. PM-KVQ (long reasoning) and Downshift (vLLM serving) both meet it. Today they either re-round
to nearest, with a dequantize-then-requantize equivalent, or keep INT8 nested codes and truncate them.
- Hybrid models are still open: GDN state plus KV at one fixed byte cap as tokens grow. Size unknown,
  but that is a different question from this conversion method.
- The 28.75 vs 38.33 gap seems large for a midpoint decoder. It comes from one model and 30 AIME
  problems; the number of samples behind pass@1 was not checked.

Strongest baseline to compare with
PM-KVQ Equivalent Right Shift: re-round to nearest with Sb=(2^b+1)S2b and the zero point unchanged.
Second: Downshift nested INT8 with midpoint fill.

Not opened: the PM-KVQ PDF (the fetch could not decode it; HTML v1 was used instead), the last 8K
characters of the Downshift HTML, and the full texts of ElasticKV, ARKV, Geodesia-KV, Gossamer,
LeapQuant and Matryoshka.
```

Sources:
- [PM-KVQ (arXiv HTML)](https://arxiv.org/html/2505.18610v1)
- [PM-KVQ (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/afb8caec018d3c8f6ef8b81fa52386fe-Abstract-Conference.html)
- [Downshift (arXiv HTML v2)](https://arxiv.org/html/2612.18060v2)
- [Matryoshka Quantization](https://arxiv.org/abs/2502.06786v2)
- [Kitty](https://arxiv.org/html/2511.18643v1)
- [KVLinC](https://arxiv.org/html/2510.05373v1)


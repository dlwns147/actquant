```text
PARTLY

The closest work already establishes joint precision allocation and recommends an order. Whether changing both precisions only when memory fills beats the best final-length static allocation and progressive KV alone remains unanswered. This matters because recurrent rounding errors accumulate throughout generation.

[Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/pdf/2611.38968), November 2026, Table 1, §§5–6.3, 8 and appendix (opened). It sweeps KV/state bit pairs, computes their combined footprint, constructs Pareto frontiers and recommends reducing KV first at long contexts. However, each run uses fixed precisions. The 4K/32K frontiers extrapolate storage while holding 512-token loss constant.

[PM-KVQ](https://arxiv.org/pdf/2505.18610v2), July 2026 revision, §3.1 and Appendix Table 8 (opened), starts at 16 bits and reduces existing KV to 8, 4 and 2 bits as allocated memory fills. It never reallocates recurrent-state bytes.

arXiv:2505.18610v2 PM-KVQ: part — pressure-triggered KV narrowing only.
arXiv:2505.18610 PM-KVQ: part — original version has the same KV-only schedule.
arXiv:2603.08727 ARKV: part — capacity triggers KV demotion or eviction.
arXiv:2612.28739 FastRebase: different — online basis updates retain offline-selected ranks.
arXiv:2609.02029 HeadWiseKV: different — windows chosen before prefill, recurrence unchanged.

Experiments already run:
- Joint study, Qwen3.5-4B GSM8K: BF16 60%, KV4 59.5%, state8 34.5%, state8 with error feedback 60%, KV4/state6 with feedback 55.5%.
- PM-KVQ, DeepSeek-Qwen-7B AIME24 pass@1: 40.21 versus KVTuner 34.17 and KIVI 32.08. This includes calibration and allocation changes.
- The demand is real but length-dependent. At 32K with KV4, shrinking state16 to state6 saves approximately 5% of combined storage. Error feedback also requires a full-precision residual during generation, undermining nominal savings.

Strongest comparisons: optimized static joint allocations including residual costs, PM-KVQ with optimized fixed state precision, and [Downshift](https://arxiv.org/pdf/2612.18060) (December 2026), which demotes live KV under pressure.

Ten searches. All five listed papers and the cited new papers opened, including available appendices. MorphServe and STEPQuant were listing-only. No selected paper failed to open.
```
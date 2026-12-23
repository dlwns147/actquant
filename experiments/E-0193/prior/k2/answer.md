```text
PARTLY

Joint allocation and progressive precision reduction have each been demonstrated. I found no published method that optimizes the order of lowering both live memories during one generation under a fixed byte cap. This matters because recurrent quantization errors affect subsequent writes, and the best static allocation need not yield the best transition sequence.

Closest work opened

[Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/pdf/2611.38968), November 2026, §§4.4–4.5, Fig. 4, Appendix. Defines the same combined budget, sweeps paired precisions and selects Pareto-optimal configurations by context length. It simulates quantization and extrapolates 512-token loss to 4K and 32K footprints. It never switches configurations during generation.

[PM-KVQ](https://arxiv.org/pdf/2505.18610v2), July 2026 revision, §§3.1–3.2, Table 4, Appendix D. Starts at high precision, shrinks existing KV when memory fills, and assigns block precisions by sensitivity. No recurrent state.

[StateTier](https://arxiv.org/pdf/2612.07603), December 2026, §4, Tables 2–3. Shares one elastic byte pool across KV and recurrent states. Running states remain FP32. Resting checkpoints become INT8.

Experiments already run

Joint quantization Table 1 and Fig. 5 show Qwen3.5-4B GSM8K accuracy of 60.0% BF16, 59.5% KV4, 34.5% state8, and 60.0% state8 with error feedback. Feedback requires an additional full-precision residual. PM-KVQ Table 4 reports 38.33% AIME24 pass@1 versus 12.08% for direct shifting. HeadWiseKV extends verified context from 114K to 161K. Memory pressure and asymmetric precision sensitivity are real. Optimal switching order remains untested.

Strongest comparison: PM-KVQ with protected recurrent state, alongside the best static joint allocation at equal measured peak bytes, including residuals and conversion workspace.

Near papers — opened full texts and supplementary material where available, except Q-Mamba (ACL abstract opened, PDF inaccessible, OpenReview browser check). LeapQuant and SinkState seen only in listings.

arXiv:2609.02029 HeadWiseKV: part — static KV windows, native recurrence.
arXiv:2603.08727 ARKV: part — online KV demotion and eviction only.
arXiv:2505.18610v2 PM-KVQ: part — progressive KV shrinking only.
arXiv:2607.16184 PagedWeight: part — KV pressure triggers expert-weight demotion.
arXiv:2611.07552 SPARE: part — offline recurrent rank allocation.
arXiv:2609.33536 ElasticKV: part — pressure-driven KV fidelity changes only.
doi:10.18653/v1/2025.findings-acl.551 Q-Mamba: part — fixed recurrent quantization, abstract evidence.
arXiv:2606.15007 Nemotron 3 Ultra: part — fixed FP16 stochastic state rounding.
arXiv:2612.22039 When to Remember: different — schedules admission and retention, not precision.
```
# E-0101 — feasibility (PARK missing fact) for K1 of batch 261212-0303-R-G29-2553d1: can a source-split KV width allocation be judged against PM-KVQ and KVTuner at one measured peak within 64 GPU-h?

kind: feasibility probe (no win / kill rows; a count and a pilot whose numbers decide the gate's named action).
- Id: E-0101
- Gap: K1 (scouts/261212-0303-R-G29-2553d1/repair_1_claude.md): with PM-KVQ's {2,4}-bit menu and block-sensitivity ranking,
  assign 4-bit rows to the generated trace rather than the long prompt (source-split), at a common measured B16 peak
  (2.67-bit tier; prompt, cap, buffers, metadata charged). Gate (gate_codex_r1.md): PARK strong, missing fact below.
- Missing fact (gate, verbatim): "Can the eligible workload resolve the joint deployment decision at the measured peak
  within 64 GPU-hours? Count prompt-dependent items meeting the >=16K input cutoff, then run a small paired B16 pilot at
  the 32K decode cap. Measure peak and throughput and use the observed paired discordances to price both comparisons,
  especially the -2-point KVTuner margin. Advance if the attainable precision supports the joint decision. If it cannot
  distinguish an acceptable tie with KVTuner within budget, return the deployment claim for revision before the main run."
- Inputs: E-0099 manifest (LongBench v2 CoT and other long-input items, Qwen3.5-4B hybrid, dense Qwen3-8B), E-0098 packed
  arms A2 (KVTuner pick) and A3 (PM-KVQ, packed98.py) and engine97 (per-layer widths; Tmax fix), W4 awqclipstd.
- Steps: (1) count eligible prompt-dependent items (>= 16K input after template, fit with a 32K decode cap) per model;
  (2) build the source-split arm (prompt rows vs generated rows at different widths inside PM-KVQ's menu / ranking, solved
  to the tier) packed, known-answer tested; (3) pilot: 48 items x arms {PM-KVQ, KVTuner, source-split} at B16, cap 32K,
  recommended sampler, per-item seeds; measured whole-engine peak per arm; tokens/s; (4) paired discordances ->
  units needed for PM-KVQ superiority (+5, 95%) and KVTuner non-inferiority (-2) within 64 GPU-h.
- Output: the decision the gate named (advance / return for revision), with the numbers.
- Budget: <= 8 GPU-h. Where: Slurm RTXPro6000 / gs15 free GPUs (hybrid bitwise only on RTXPro6000).

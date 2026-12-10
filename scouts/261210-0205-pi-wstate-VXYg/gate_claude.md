## K1: REJECT, incremental

**1. The registered win is nearly ruled out by a cell already run.**
- The proposal's "W3 build that does not collapse" at .740 is E-0076's W3 AWQ-clip arm, which already used KV4 + PACE48.
- At W4, PACE48 − S8EF = .807 − .803 = +.004. An interaction of −.08 or lower therefore needs S8EF at W3-clip to reach **about .816 or higher**.
- That is above S8EF at W4 (.803) and near BF16 (.827). S8EF would have to make 3-bit weights better than 4-bit ones.
- If S8EF recovers the whole W3 loss and returns to .803, the interaction is only about −.067. The −.167 came from the collapsed GPTQ build, which the candidate itself sets aside. Fresh items add noise but do not move this expectation.

**2. The kill is out of reach if separability is true.**
- The only measured codec contrast (W3 GPTQ, n=300) has a 95% half-width of about .065. The W3-clip vs W4 contrast has .04.
- Even at .04 for each codec contrast, the interaction's half-width is about .057. If the true interaction is zero, its lower bound falls below −.05.
- A clean null therefore returns HOLD, and the further contrast against KV2 is noisier still.

**3. Neither result changes the T-4 allocation.**
- E-0076's use rule already set the menu to W4 only, and at W4 the codecs tie.
- S8EF (60.6 MiB/seq) is larger than FP32 state (48), so the contrast is really uncompressed versus compressed state.
- The batch-16, 128K formulas say W3 saves 0.4 GiB over W4, while S8EF costs about 0.8 GiB more than PACE48. W3 + S8EF is thus worse on memory than W4 + PACE48 there. Only below about batch 8 could it save memory.

**4. The premise is wrong, and the nearest published result points the other way.**
- "Every hybrid state codec is evaluated on full-precision weights" is false. arXiv:2611.01864 (§5, Table 8) crosses weight/activation and state bits on Qwen3.5-9B.
- The AIME loss from an INT8 state is 82.3→79.5 at BF16 and 73.5→70.9 at W4A8, or 2.8 vs 2.6 points.
- It concludes that the state loss "does not increase consistently as W/A precision decreases". I read this through fetch summaries, not the raw table.
- PACE already ranks heads "once per checkpoint", so recalibrating on the W3 model is the published procedure. The stale mask is our own deviation.

**5. The mechanism is not identified.**
- "The recurrent write depends on the quantized weights" predicts nothing that a drained margin does not.
- KV2 is not a size-matched control. It already costs about .11–.14 at W4, where PACE48 costs nothing, so the two start from different points on a bounded scale.

**What remains open:** W3 × state on long generation is unpublished. A win would be one sentence: "near weight-induced collapse, a compressed state costs more than an uncompressed one." Reviewers would call that incremental. A loss confirms 2611.01864.

**Not PARK:** the missing cell, S8EF on W3-clip, leaves the W4 menu unchanged in the batch-16 regime.

```gate
gate:
- {id: "K1", verdict: REJECT, class: incremental, pattern: "peripheral", parent: "", missing: "", searched: "2026-12-10; joint weight + recurrent-state quantization hybrid GDN Qwen3.5; super-additive weight x KV quantization reasoning; Mamba/SSM state + weight joint quantization calibration; state quantization combined with AWQ/GPTQ 3-bit weights; internal grep: E-0068, E-0076, PACE48, W3, interaction, separab, additiv", nearest: "arXiv:2611.01864 sec. 5 Table 8 (W/A x state on Qwen3.5-9B); arXiv:2611.38968 (KV x state weakly super-additive, vanishes at 9B, weights bf16); arXiv:2610.29545 (PACE ranking computed once per checkpoint); internal E-0068 (done, audited), E-0076 (done, W4-only use rule); no parent claim or matching graveyard entry found", shown: "2611.01864 (via fetch summary): INT8-state AIME loss 2.8 pt at BF16 vs 2.6 pt at W4A8; 'additional loss from state quantization does not increase consistently as W/A precision decreases'. Internal: codecs tie at W4 (.803/.807); W3-clip + KV4 + PACE48 = .740; menu W4 only; W3 saves 0.4 GiB at 128K x16 while S8EF costs about 0.8 GiB more than PACE48", open: "W3 x state interaction on long generation is unpublished, but W3 is off the T-4 menu", reason: "Win needs S8EF at W3-clip >= about .816, above S8EF at W4 (.803): nearly precluded by E-0076. Kill (lower 95% > -.05) is unreachable at a true zero interaction with n=300 (half-width >= about .057), so a null returns HOLD. Neither outcome changes the W4-only allocation at batch 16. The full-precision-weights premise is false (2611.01864), recalibration per checkpoint is already PACE's procedure, and KV2 is not a size-matched control.", contribution: "Near weight-induced collapse, a compressed recurrent state costs more than an uncompressed one (incremental); a loss confirms 2611.01864."}
```

No `searches` block: the papers I relied on are already in `knowledge/literature` or `process/frontier.md`.

Sources: [2611.01864](https://arxiv.org/html/2611.01864), [2611.38968](https://arxiv.org/html/2611.38968v1), [2610.29545](https://arxiv.org/html/2610.29545v1), [2610.39931](https://arxiv.org/html/2610.39931v1), [2609.38166](https://arxiv.org/html/2609.38166v1), [2609.30950](https://arxiv.org/html/2609.30950)

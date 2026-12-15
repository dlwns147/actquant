## 3b. Evaluation suite (versioned: Suite v1, 2026-12-13; user directives D-066..D-088)
- Decision: hybrid joint KV + recurrent-state allocation by length (G-31). Model Qwen3.5-4B (verdicts), weights W4 AWQ awqclipstd
  (fixed), thinking chat template, sampler = model's recommended (temperature / top-p / top-k), per-item seed SEED_BASE + idx.
- Long output: MATH test (EleutherAI/hendrycks_math), items short200 (Level 1-2, seed 100121) + e90 (E-0090) + new200 (E-0097),
  generation cap 16,384 tokens (D-086), scorer finalize87 (boxed answer, capped = 0); bins by own / fp output length <4K, 4-8K, 8-16K, cap.
- Long input: RULER-hard (multikey NIAH-3, variable tracking, cwe, qa_2) at 8K / 16K / 32K, 50 generated instances per task and length,
  string-match scorer (E-0106 run106 / tasks99); bins = input length.
- Arms (joint grid, KV g128 = KIVI K per channel / V per token, groups of 128, Hadamard, recent tokens bf16 until the group completes):
  KV {4, 3, 2} x state {fp32, GGA+PW 5.78 b}; A0 = bf16 KV + fp32 state reference.
- Memory unit: bytes per sequence = KV payload + g128 scales / zeros + bf16 window + state codes + PW queue, at the item's length.
- Runtime: research iterations on stock vLLM 0.35 with fake quantization of KV and state at the packed codec's exact values (D-088);
  measured-runtime-memory claims on the packed engine (engine98t / engine98k). Baselines: strongest published (frontier.md), their
  released code where it exists.

## 4. Baseline (S0 calibration target)

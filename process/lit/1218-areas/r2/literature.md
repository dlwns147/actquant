# Literature map: periodic rounding; buffered updates; delayed state writeback

2 papers (newest 2026-10); showing 2. Ids listed here need not be searched again.

- arXiv:2610.29545 (2026-10) PACE: Periodic and Channel-Aligned Encoding of Four-Bit Recurrent States
  - result: At 6.44 state bits/value, 4B MATH-500 62.6 versus DAMP 58.2; RULER-32K tied at 100.
  - assumption: Periodic rounding and buffered updates.
  - endpoint: Per-benchmark score at equal resident state cost.
  - open: Task gains differ even at equal state bytes.
  - contradicts: Beats the authors' DSQ implementation at equal resident bits on all four backbones. DSQ omits original Q-Mamba fine-tuning. The default mixed buffer helps on the three larger models and loses on 4B.
- arXiv:2609.38166 (2026-09) LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization
  - result: In its 64K state-error experiment, moving writeback to every 16 tokens reduced error by 100× in BF16 and 39× in INT8.
  - assumption: Buffered updates carry the intervening writes and keep the main state from being rounded inside the window.
  - endpoint: Recurrent-state error through 64K and separate serving evaluations.
  - open: Whether chunk-calibrated loss preserves the ordering of live KV–state exchanges under per-token writeback.
  - contradicts: 표 1에서 매 디코드 스텝마다 상태를 재양자화하는 저비트 기준선들을 앞선다. 보정 저장량과 쓰기 주기도 함께 달라진다.

## Searches already made

- Gated DeltaNet chunk-prefill versus per-token writeback, periodic rounding, and lost sub-grid updates -> The papers measure or repair cadence-dependent state distortion. They leave open certification of an equal-memory exchange against live KV.

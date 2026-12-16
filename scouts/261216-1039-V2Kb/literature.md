# Literature map: cause of gradient-cost vs teacher-forced-JSD state allocation gap in hybrid GDN models (exposure, persistence, precision range, calibration domain)

3 papers (newest 2026-08); showing 3. Ids listed here need not be searched again.

- arXiv:2608.06564 (2026-08) Which Decisions Low-Bit Quantization Breaks, and How to Predict Them
  - result: m' = c m + b + eps; constant-sigma assumption rejected in 8-38% of conditions by kind; GPTQ reruns differ by up to 13 points in one flip rate; KV-cache forecast error 0.6 points
  - assumption: Gaussian residual independent of the margin
  - endpoint: first-token flips; fetched summary in two parts
  - open: item-level persistence across rounding draws; mixed allocations at equal bytes; multi-token copying
- arXiv:2604.10044 (2026-04) LoopGuard
  - result: Loops come from heads locking onto a narrow recent suffix of the generated history; pruning repetitive tail spans cuts loop incidence by more than 90 points on LoopBench
  - assumption: Loop persistence is an attention-collapse feedback through the cache
  - endpoint: Loop incidence on LoopBench
  - open: Quantized KV not shown; failure to close without looping
- arXiv:2601.05693 (2026-01) Circular Reasoning: Understanding Self-Reinforcing Loops in Large Reasoning Models
  - result: Loop onset is preceded by an attention anomaly on high-entropy tokens; persistence comes from a V-shaped sink-plus-recent attention pattern; CUSUM gives early prediction
  - assumption: Attention patterns cause rather than reflect loops
  - endpoint: Loop onset and detection
  - open: Compression; long-range self-reads

## Searches already made

- after:2026-12-09 arxiv hybrid LLM recurrent state quantization Gated DeltaNet persistence modes transition product slow subspace precision Qwen covariance projected recurrent state compression -> Plane은 value 부분공간의 닫힌 전이를 보였다. DAMP의 GDN 감쇠 순위는 head 단위다. 긴 자연 생성에서 어느 정도의 잔차 투영이 충분한지는 남아 있다.

# Literature map: joint bit allocation across weights, attention-layer KV cache and recurrent state in hybrid Gated-DeltaNet / SSM models at matched resident bytes (including quantizer side storage: scales, pivots, residual buffers); where a byte buys the most accuracy in a hybrid and how that depends on context length (thesis T-4)

1 papers (newest 2026-09); showing 1. Ids listed here need not be searched again.

- arXiv:2609.38169 (2026-09) STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization
  - result: On Kimi-Linear-48B-A3B, the nominal four-bit ablation mean was 58.87 for STEPQuant versus 30.35 for adapted Q-Mamba with the same allocation and FP16 pivots. At six bits it was 63.67 versus 60.87. Six-bit state compression reached 5.03× on Qwen3.8-27B and 5.08× on Kimi.
  - assumption: Head lifetime and error magnitude determine bit allocation. Key-row impact informs a two-axis scale fit. Prompt chunking and sparse full-precision pivots are part of the recipe.
  - endpoint: Within-paper ablation score, Table E7. Seven long-generation and six short-generation tasks in the main evaluation. State and reserved serving memory are measured separately.
  - open: The reported total-memory savings depend on concurrency and weight precision. The original quality experiments use larger models than Qwen3.5-2B/4B.
  - contradicts: Beats adapted Q-Mamba with matched pivots and allocation. Later GGA substantially improves STEPQuant@4 on Qwen3.5-4B/9B, especially on long math generation.

## Searches already made


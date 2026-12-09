# Qwen3.5-2B memory model (analytic, from config.json; PI 12-09)
Layout: 24 layers = 18 GDN + 6 full attention (3, 7, 11, 15, 19, 23); attention 8 q heads, 2 KV heads, head_dim 256;
GDN 16 heads, k / v head dim 128; state dtype float32 (mamba_ssm_dtype); conv kernel 4.
- KV per token (6 layers x K,V x 2 heads x 256) = 6,144 values = 12 KiB in BF16. Grows with batch x seqlen.
- Recurrent state per sequence (18 x 16 x 128 x 128) = 4.72 M values = 18 MiB FP32 (9 MiB BF16); conv state 0.6 MiB.
  Fixed per sequence; equals the BF16 KV of 1,536 tokens.
- Weights: decoder linears 2,618 MiB BF16 (W3 RTN g128 = 532 MiB measured in E-0059; W4 ~675, W2 ~390 estimated);
  tied embedding / LM head 970 MiB BF16 (usually kept). Fixed, shared across the batch.
KV estimates: KV4 = BF16/4 x 1.25, KV2 = BF16/8 x 1.5 (scale overhead, KIVI-like); state 8 / 4 bit without scale overhead.

| batch | seqlen | KV BF16 | KV4 | KV2 | state FP32 | state 8b | state 4b | W (16 / 4 / 3 / 2 bit) |
|---|---|---|---|---|---|---|---|---|
| 1 | 4K | 48 | 15 | 9 | 18 | 4.5 | 2.3 | 2618 / 675 / 532 / 390 |
| 1 | 32K | 384 | 120 | 72 | 18 | 4.5 | 2.3 | same |
| 1 | 128K | 1536 | 480 | 288 | 18 | 4.5 | 2.3 | same |
| 8 | 32K | 3072 | 960 | 576 | 144 | 36 | 18 | same |
| 8 | 128K | 12288 | 3840 | 2304 | 144 | 36 | 18 | same |
| 64 | 4K | 3072 | 960 | 576 | 1152 | 288 | 144 | same |
| 64 | 32K | 24576 | 7680 | 4608 | 1152 | 288 | 144 | same |
(MiB)
Regimes: (1) one long request: weights dominate up to ~218K BF16-KV tokens (W16) or ~56K (W4); state is negligible
(18 MiB). (2) long context x batch: KV dominates everything (8 x 128K: 12 GiB BF16). (3) many short requests (64 x 4K):
state FP32 1.15 GiB is comparable to KV4 (0.96 GiB) and above W4 (0.66 GiB) — the only regime where state bits matter
for memory. State bits matter for ACCURACY in every regime (literature: 4-bit state ~1 nat vs KV4 <= 0.03).

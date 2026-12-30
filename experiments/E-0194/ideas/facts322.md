# Facts for round i19 (12-31 02:40). Numbers only
User 12-31 02:27: "다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임" (fetch and test small models of other hybrid architectures too; the aim is a method that holds for hybrid models in general).
Everything measured so far is ONE architecture: Qwen3.5-4B (24 GatedDeltaNet + 8 attention layers).
## Small hybrids at hand or being fetched (elements from their config files)
| model | recurrent | attention | state elements | KV elements a token | state = KV of how many tokens at equal bits |
|---|---|---|---|---|---|
| Qwen3.5-4B (ours) | 24 GDN x 32 heads x 128 x 128 | 8 x 4 KV heads x 256 | 12.6 M | 16,384 | 768 |
| NVIDIA-Nemotron-3-Nano-4B (on disk, reasoning) | 21 Mamba-2 x 96 heads x 80 x 128 | 4 x 8 x 128 | 20.6 M | 8,192 | 2,520 |
| Falcon-H1-1.5B-Deep-Instruct | 66 layers, EACH Mamba-2 (24 x 64 x 256) and attention in parallel | 66 x 2 x 128 | 26.0 M | 33,792 | 768 |
| Falcon-H1-3B-Instruct | 32 parallel, 32 x 128 x 256 | 32 x 2 x 128 | 33.6 M | 16,384 | 2,048 |
| Falcon-H1-Tiny-R-0.6B (reasoning) | 44 parallel, 24 x 64 x 128 | 44 x 2 x 64 | 8.7 M | 11,264 | 768 |
| Jamba-Reasoning-3B (reasoning) | 26 Mamba-1, 5,120 channels x 16 | 2 x 1 x 128 | 2.1 M | 512 | 4,160 |
| granite-4.0-h-micro (instruct) | 36 Mamba-2 x 64 x 64 x 128 | 4 x 8 x 64 | 18.9 M | 4,096 | 4,608 |
Olmo Hybrid 7B is GatedDeltaNet again and not small; LFM2.5 has no accumulating state (short convolution).
## State update
GDN: S_t = a_t S_{t-1} (I - b_t k k^T) + b_t v k^T (erases what the key reads, then writes). Mamba-2: S_t = a_t S_{t-1} + dt x B^T, a_t one number a head; no key-wise erase. Mamba-1: S_t = A_t o S_{t-1} + B x elementwise, a_t for every channel and state index (no matrix head; no rank-one write shared by a head).
## What of our method is written for GDN
Generic: price = half the squared effect of a unit's rounding error on later log-probs (gradient, fixed texts); one queue over state heads and KV heads by damage a byte; 8-slot full-precision write queue whose slots fill and are folded together (state encoded once in 9 writes). A Mamba-2 slot = x (head dim) + B (128 or 256) + dt.
GDN-specific: fitted write correction (b, c), gain in answers not shown (six cells +2.25 [0.0, 4.5]); 2-bit dither; packed kernels.
## Present results on Qwen3.5-4B that would have to carry over
- Own diagnostic (counters, content), cap .50 / .60: X 63.3 / 70.6 right lines against the best PM-KVQ form 52.2 / 62.9. Maths and puzzles .50: X ahead by reach (N4 +16.5, N8 +12.8, N16 +11.5 over the best form); at .60 to .80 mostly level.
- KL of the real queue: state cuts and KV cuts add within 3 % (4K, 8K). Whole-model price of a state cut measured / forecast .77 to 1.49 by width.
- (bits, slots) format: .902 (4K), .979 (8K) of the fixed-8-slot arm's KL on given texts; answers being read now.
- Damage of a state cut builds up over about 1,000 tokens, of a KV cut at once.
- Prior small harness (E-0186, transformers, slow, batch small) already fake-quantises GDN and Mamba-2 state every token on Nemotron-9B-v2, granite, Nemotron-3-Nano-4B. RTN 8 bit KL to exact on Nemotron-9B-v2: .087 a token against .017 on Qwen3.5-9B; 6 bit 5.6, 7 bit .22, 9 bit .008, 10 bit .004 (one text): naive Mamba-2 state rounding at every write fails between 6 and 7 bit.
- Nemotron-3-Nano-4B ended all 24 maths prompts in 137 to 860 tokens (temperature .6), so maths may be too short there.
- vLLM 0.35 (gs14) has nemotron_h, falcon_h1, granitemoehybrid, olmo_hybrid; no jamba file by that name.

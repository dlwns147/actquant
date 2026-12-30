### 1. User Goal, Exclusions, and What the Results Leave Open

The user wants a principled, hardware-friendly method that dynamically shrinks recurrent state and KV cache together during generation under a fixed runtime memory cap (2026-12-24), aiming at three contributions—(1) effective and efficient score + search, (2) a state quantization method for dynamic mixed precision, and (3) distinctive properties of the joint setting (2026-12-30)—that **generalize across hybrid architectures**, not only GatedDeltaNet (2026-12-31). The user excluded added forgetting / stopping-based scores unless proven general (12-29), token-position units / eviction now (12-29), slow judge-scored benchmarks (12-30), heuristics, and claims resting only on rivals' poor memory utilization (12-28).

On Qwen3.5-4B (GDN), our records establish that one-queue lowering (X) beats PM-KVQ at 0.50 cap mainly via longer reach, state and KV KL add within 3% (step 318b), and folding once in 9 writes (G) cuts KL 22–35% (step 300e) and gains +3.8 [2.0, 5.8] on 720 counters (step 305b). However, `facts.md` omits three critical limits in `results.jsonl` and `E-0186`:
1. On Qwen3.5-4B N8 maths+puzzles, G lost to X (-3.5 / -4.5, step 305a) because cleaner state delayed closing; on KOR-Bench logic X has no lead over best PM-KVQ (+1.9 [-3.8, 7.7], step 306) and no content loss inside common reach (step 320).
2. Qwen3.5-4B's state equals only **768 KV tokens**, so KV carries 66% of KL and state cuts only 10–18% (step 318b). By contrast, Nemotron-3-Nano-4B (2,520), Falcon-H1-3B (2,048), Jamba-3B (4,160), and Granite-4.0-h-micro (4,608) have 3–6× higher state-to-KV ratios.
3. E-0186 already showed that under per-write RTN, **Mamba-2 (Nemotron-3-Nano-4B) collapses at 6–7 bits** (KL 8.58 / 1.74 nats/tok; 8-bit 0.130 vs Qwen's 0.010), needs +3 bits for equal KL, inflates prefix state energy by +26–112%, and concentrates 89% of residual energy in layers 0–1.

---

### 2. Competing Causes of Non-Transfer

Three mechanisms compete to govern whether our method carries over outside GDN:
- **C1 (Open-loop recurrence & outliers in Mamba-2/1):** GDN ($S_t = a_t S_{t-1}(I - b_t k_t k_t^\top) + b_t v_t k_t^\top$) has L2-normalized keys and contractive key-wise erasure. Mamba-2 ($S_t = a_t S_{t-1} + \Delta_t x_t B_t^\top$) has only scalar decay $a_t$ and unnormalized, outlier-heavy $x_t, B_t$. *Predicts:* Folding once in 9 writes either rescues Mamba-2 at 4–6 bits (if re-quantization frequency drives the collapse) or still fails due to channel outliers (requiring per-channel/group scaling).
- **C2 (Write-queue byte geometry):** An 8-slot FP8 write queue is cheap only for matrix heads ($P \times N \gg P+N$: 12.6% of 8-bit state in GDN $128\times128$; 16.4% in Nemotron Mamba-2 $80\times128$, or ~8% sharing $B_t$ per group). In Mamba-1 (Jamba-3B: $5120 \times 16$), 8 slots of $(x_t, \Delta_t)$ per channel cost ~100% of an 8-bit state. *Predicts:* Fold-once transfers to Mamba-2 hybrids, not Mamba-1.
- **C3 (State-dominated memory regime):** At 3–6× higher state-to-KV ratio, state cuts occur earlier and carry a larger KL share; first-order gradient pricing and state/KV additivity may break if layers 0–1 respond nonlinearly (E-0186 r22).

**Best supported:** C1 + C2 + C3 together (E-0186 directly evidences C1; config arithmetic proves C2 and C3).

---

### 3. General Method and the ONE First Test

**Model order:** (1) **Nemotron-3-Nano-4B** (on disk, interleaved Mamba-2 + attention, 2,520 KV-equiv tokens, `nemotron_h` in vLLM 0.35), then (2) **Falcon-H1-3B-Instruct** (parallel Mamba-2 + attention, 2,048 KV-equiv tokens, `falcon_h1`), then (3) **Granite-4.0-h-micro** (4,608 KV-equiv tokens).

**Changes for generality:**
- **Drop** GDN-specific fitted write correction $(b, c)$ (unproven in answers: +2.25 [0.0, 4.5]; redundant under fold-once, step 299) and 2-bit quad dither.
- **Keep & generalize:** (i) First-order gradient price $\frac{1}{2}\sum (\frac{\partial \ell}{\partial S}\cdot \epsilon)^2$ per freed byte on calibration texts; (ii) one shared greedy queue over recurrent heads and KV heads (KIVI g128 + Hadamard + signs + 128-token exact window); (iii) **Mamba-2 fold-once codec**: 8-slot FP8 write queue storing $(x_t \in \mathbb{R}^P, \Delta_t, a_t)$ per head and $B_t \in \mathbb{R}^N$ once per Mamba-2 group, folded exactly every $P=9$ writes via $S_{t+9} = (\prod_{i=1}^9 a_{t+i}) S_t + \sum_{j=1}^9 (\prod_{i=j+1}^9 a_{t+i}) \Delta_{t+j} x_{t+j} B_{t+j}^\top$, then quantized once per $N$-row (period $P=9$ from Qwen step 299; no tuned constants).

**First test (Nemotron-3-Nano-4B, fake-quant in torch/vLLM, ~2–3 GPU-h):**
Use 16 multi-turn / interleaved-counter texts of 4,096 tokens (single-turn maths ends in 137–860 tokens, E-0186 r11).
- **Part A (Codec viability, 8 texts, 2,048-token window):** Uniform state at 8/6/4/3/2 bit, **every-write RTN** vs **fold-once ($P=9$)**, measuring KL to FP32 state.
- **Part B (Price + one-queue transfer, cap 0.50 at 4K; price on 8 texts, evaluate KL on 8 held-out texts):** Arms: **G** (one queue, fold-once), **G-state-only** and **G-KV-only** (additivity), **G-shuffled** (same cuts on shuffled Mamba-2 heads), and **PM-KVQ** on fixed 8-bit fold-once state.

**Forecast:** Exact Mamba-2 fold-once KL is unknown (measure Part A first); from Qwen step 299 (0.06–0.26× KL) and E-0186 r33 (6b RTN 8.58), fold-once should cut 6b KL $\ge 5\times$ and keep 4b finite, with G / G-shuffled $\le 0.5$ and state+KV interaction $\le 10\%$.
**Kill numbers (showing GDN-specificity):** (1) Fold-once 4-bit KL $> 1.0$ nat/tok or $< 2\times$ below every-write; OR (2) G / G-shuffled $> 0.85$ or state×KV interaction $> 25\%$ of total KL.
**Next step:** Both pass $\rightarrow$ run natural-generation accuracy on Nemotron (counters + KOR logic) and replicate Part A+B on Falcon-H1-3B. Kill 1 $\rightarrow$ fix Mamba-2 scaling axis / outlier suppression before allocation. Kill 2 $\rightarrow$ inspect layers 0–1 nonlinearity and closed-loop pricing.

---

### 4. What Not to Do Now, Owed Items, and Earlier Mistakes

- **Not now:** Packed CUDA kernels for Nemotron/Falcon (wait for Part A+B); Jamba-3B (Mamba-1 breaks queue geometry and lacks vLLM 0.35 support); porting `(bits, slots)` variable periods (2% KL at 8K on Qwen; wait for step 318 answers) or $(b, c)$ write correction.
- **Owed items:** `owed 1, 2, 5, 8, 12, 13, 16` are required before crediting Qwen/final equal-memory claims, not before this transfer gate. `owed 19` (KV timing on Qwen) loses priority because Qwen's 66% KV KL share is an artifact of its tiny 768-token state.
- **Wrong earlier decision:** Spending 300+ steps tuning Qwen3.5-4B alone (where state is tiny) without checking Mamba-2 transfer after E-0186 already flagged Mamba-2's 6–7 bit collapse.

---

### 5. Nearest Published Work and User Question

Nearest papers: **arXiv:2611.38968** (joint KV+state quantization, static uniform widths + 16-bit error feedback; no per-head dynamic lowering); **Q-Mamba** (ACL Findings 2025) and **Quamba2** (ICML 2025) (static pure-SSM PTQ; no attention KV or dynamic cap); **PM-KVQ** (2505.18610v2) and **Downshift** (2612.18060) (dynamic KV only); **BDR+LRB** (2610.15709) (periodic merge on static GDN only). None combines dynamic per-head state+KV lowering with a fold-once state codec across both GDN and Mamba-2 hybrids.

**Question for the user:** Because an 8-slot write queue costs roughly as much as an entire 8-bit state on Mamba-1 (Jamba-3B), is generality across matrix-state hybrids (GDN and Mamba-2) sufficient for your goal, or must Mamba-1 be covered with a separate state codec?

Requirements:
- 2026-12-24 ("정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥"): Kept fixed-cap dynamic joint state+KV lowering as the core tested in Part B.
- 2026-12-28 ("지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임" / "우리만의 기여가 없음"): Dropped GDN-only heuristics and structured Part A+B to test our own score, queue, and fold-once codec directly against shuffled/every-write controls.
- 2026-12-29 ("망각을 잘해서 정확도를 올리는건... 일반적으로 적용되는게 아닌거 같은데?" / "토큰 단위는 지금 규려할게 아니라니까"): Excluded added forgetting and token-position units; units remain per-head state and per-head KV.
- 2026-12-30 ("1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법..."): Tested both (2) fold-once codec (Part A) and (1) gradient price + one queue (Part B) in the first cross-architecture gate.
- 2026-12-31 ("다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임"): Made Nemotron-3-Nano-4B (Mamba-2) the immediate first test, followed by Falcon-H1-3B, and deferred Qwen-only tuning (`owed 19`).

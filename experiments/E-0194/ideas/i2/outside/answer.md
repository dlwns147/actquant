### 1. Evidence

Present method **X** lowers individual recurrent-state heads (768 heads, 8→6→4→3→2 bit + FP8 PW queue) and KV heads (64 K/V units, 4→3→2 bit) in one greedy queue ordered by squared first-order log-prob damage per freed byte, with per-(head, width) least-squares write constants $(b,c)$ ([facts.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i2/outside/facts.md#L4-L6)). On Qwen3.5-4B (W4, 200 items × 2 seeds, no added forgetting), X scores ([facts.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i2/outside/facts.md#L7)):

- **0.50 cap** (X / PM-KVQ on fixed 8-bit state / static split): **64.2 / 28.0 / 1.2%** (4K), **58.2 / 34.8 / 0%** (8K), **65.5 / 52.5 / 0%** (16K).
- **0.60 cap**: **75.2 / 50.8 / 47.0%** (4K), **66.5 / 62.8 / 37.2%** (8K), **68.5 / 64.8 / 37.0%** (16K).

Every arm is **95–100% right on texts that finish**; **100% of X’s loss** is texts still running at full memory (0.50: 34.5–39.8%) or at the target length (0.60: 24.8–32.0%, where X never hits full memory; [question.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i2/outside/question.md#L345-L353)). Crucially, at 0.60 N16, **PM-KVQ on a plain 8-bit state that is never lowered** still leaves 33.0% unfinished at the target length (64.8% right vs X’s 68.5%, neither hitting full memory; [question.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i2/outside/question.md#L353)).

Every lever inside X’s current decision space has already been bounded small or refuted:
- **Closed quantity** (chosen by every attempt so far): a per-unit scalar damage price $c_{u,w}$ driving a per-sequence greedy bit-width queue $w_u(t)$ and static per-(head, width) write constants $(b,c)$.
- **Score & order**: published GGA gradient cost has rank correlation 0.97–0.99 with X; one fixed joint order loses 1–3% in forecast damage; per-text oracle prices save 1–8%; state×KV cross terms ≈ 0 ([facts.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i2/outside/facts.md#L10); [question.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i2/outside/question.md#L319)).
- **State buildup dynamics**: pricing the 64→2,048-token damage ramp with each head’s real age cuts held-out damage by 0.2–1.2% ([facts.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i2/outside/facts.md#L11)).
- **Stepwise vs one-shot state drop**: X leads one-shot lowering to fixed widths (Z) by only +4.5 [1.8, 7.2] pp at 0.50 (post hoc, widths also differ; [facts.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i2/outside/facts.md#L8)) and +1.8 [−5.3, 8.8] pp at 0.60 N4 ([question.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i2/outside/question.md#L347)).
- **Write-loss correction**: inside X at 0.50, $(b,c)$ on vs off gives +3.0 [−2.8, 8.8] (4K) and +2.0 [−3.5, 7.5] (8K), not resolved from 0; a derived orthogonal write fails to lower read error ([facts.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i2/outside/facts.md#L12-L13); [question.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i2/outside/question.md#L355-L358)).
- **Hard reach wall**: because all methods share the same floor widths (2-bit state = 5.75 MB, 2-bit KV = 0.59 MB/128 tok, 128-tok window), every method hits full memory at the **exact same maximum length** $T_{\max}$ ([question.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i2/outside/question.md#L319)).

The one large measured effect on record—equal-byte state plans differing by up to 1,393 tokens (6.4 MB of 2-bit KV vs 7.6 MB freed by the whole state drop; [facts.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i2/outside/facts.md#L15))—acts through output length/stopping, which is excluded as an objective or intervention ([facts.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i2/outside/facts.md#L3)), and fixed-text KL does not order it ([facts.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i2/outside/facts.md#L14)).

---

### 2. Question, then Problem

The question in [question.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i2/outside/question.md#L3) ("Why is HX1017 best...") is superseded by the 12-28 user request in [facts.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i2/outside/facts.md#L2): identify a problem that arises specifically when mixed-precision state and KV are lowered together during generation under a fixed memory cap, and solve it without heuristics, added forgetting, or a non-termination score.

**Verdict: `no defensible gap` under the current single-sequence, fixed-menu, no-forgetting constraints.**
Why:
1. **Unmeasured ceiling**: the unlowered baseline **C0** (W4 + 8-bit state + PW + 4-bit KV, **no memory cap**, no added forgetting) has **never been measured** on N4/N8/N16 with the current KV code. Because X at 0.60 never hits full memory yet already beats unlowered-state PM-KVQ at 0.60 N16 (68.5 vs 64.8%), the true accuracy loss caused by dynamic lowering itself is **unknown** and may be near zero.
2. **Closed allocation room**: with $T_{\max}$ fixed by the floor widths and order/price/buildup/write-correction all bounded at ≤1–4.5 pp (within ±3–6 pp 95% CI noise on 200 items × 2 seeds), no new variant of the closed quantity can deliver a defensible gain.

**Cheapest measurement to settle whether any gap exists (< 2 GPU-h)**:
Run **C0** (W4 + 8-bit state + PW + 4-bit KV, no cap, no added forgetting) on the same N4 and N8 panels (200 items × 2 seeds, ~1.5 GPU-h on L40S/RTX PRO 6000; N16 optional if N4/N8 show headroom). Record (a) C0 accuracy at target length $L$, and (b) C0 accuracy truncated at X’s hard 0.50 token wall $T_{\max}$, i.e. $\mathrm{Acc}_{C0}(T \le T_{\max})$.

---

### 3. Hypothesis (Cause vs. Rival)

- **Cause (isolated-buffer partitioning + baseline over-length, outside source: Kamoun & Kleinrock 1980, *IEEE Trans. Commun.* COM-28(7):992–1003, [doi:10.1109/TCOM.1980.1094756](https://doi.org/10.1109/TCOM.1980.1094756))**: Most of X’s 25–32% misses at 0.60 come from W4 + plain 8-bit state naturally running past $L$ (not from lowering), and X’s extra 3–11 pp loss at 0.50 comes from **complete partitioning** (one rigid cap $B$ per sequence) hitting the hard $T_{\max}$ wall on long items while short items finish with unused memory.
  - **Prediction**: $\mathrm{Acc}_{C0}(L) - \mathrm{Acc}_X(0.60) < 3\text{ pp}$ (upper 95% CI $< 5\text{ pp}$), and $\mathrm{Acc}_{C0}(T \le T_{\max}) - \mathrm{Acc}_X(0.50) < 3\text{ pp}$.
- **Strongest rival**: Dynamic lowering of state + KV inside X actively inflates generation length via accumulated low-bit state error (`accumulated / independent = 1.7`, [facts.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i2/outside/facts.md#L16)), costing ≥ 8 pp at 0.60 or ≥ 5 pp above C0’s own $T_{\max}$ truncation at 0.50.
- **Killing result**: If $\mathrm{Acc}_{C0}(L) - \mathrm{Acc}_X(0.60) \ge 8\text{ pp}$ (lower 95% CI $> 3\text{ pp}$) or $\mathrm{Acc}_{C0}(T \le T_{\max}) - \mathrm{Acc}_X(0.50) \ge 5\text{ pp}$ (lower 95% CI $> 2\text{ pp}$), our hypothesis is refuted and dynamic-lowering codec/write-loop work is reopened.

Per Step 4, no in-scope method is proposed until C0 measures whether any headroom exists.

---

**Needs the user:** Replace per-sequence isolated caps ($B$ per text) with a **shared batch memory pool** ($N \cdot B$ across $N$ concurrent sequences; Complete Sharing of Kamoun & Kleinrock 1980, [doi:10.1109/TCOM.1980.1094756](https://doi.org/10.1109/TCOM.1980.1094756), and PagedAttention, Kwon et al. 2023, [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)), which creates a genuinely hybrid-only cross-sequence allocation problem: at batch lengths $t_1, \dots, t_N$, a KV head cut on sequence $i$ frees $\Delta b_k t_i$ bytes (linear in $t_i$) while a state head cut on sequence $j$ frees a constant $\Delta B_h$ bytes, so the global pool strictly lowers **KV on long sequences** and **state on short sequences** while finished sequences return their full state + KV to running ones—eliminating the per-sequence $T_{\max}$ wall; this lifts the per-sequence cap assumption in [facts.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i2/outside/facts.md#L3) while directly serving [CHARTER.md](file:///login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/ideas/i2/outside/CHARTER.md#L9) (`runtime memory that grows with batch x length`); cheapest check (< 0.1 CPU-h): replay the already-recorded N4/N8/N16 0.50 trajectories in random batches of $N=32$ under a shared cap $32B$ vs isolated $B$ and measure the drop in full-memory cutoffs and total forecast damage.

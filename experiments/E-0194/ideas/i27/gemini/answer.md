### 1. User Goal, Limits, and What the Results Show

The user wants a general, theory-grounded method for hybrid LLMs that shrinks recurrent state and KV cache dynamically under a fixed memory cap as output grows (2026-12-24), aiming at three contributions (12-30): (1) an effective, efficient score and search for dynamic KV + state mixed precision; (2) an effective state quantization method under dynamic mixed precision; and (3) problem-specific insights, all tested across hybrid architectures (12-31). The user ruled out token-position/eviction units now (12-29), head grouping (12-27), forced endings or accuracy in the score (12-26, 12-28), heuristic forgetting tuned to non-termination (12-29), and multi-text pools (12-28). They explicitly doubted gains that only come from rivals wasting memory (12-28) and ordered rivals rebuilt faithfully—2611.38968 with its own state code + PW, PM-KVQ with layer sensitivity + integer program—while asking which state write rule (fold once in 9 vs. every write) to align on (12-31 20:35). Only 188 of 1,600 GPU-h remain.

**What results establish (including what `facts.md` omits):**
- **Contribution 1 works in KL across three architectures.** Our stored-path Fisher price (replaying each head's codec recursion on exact inputs) matches the single-cut oracle ceiling on Falcon-H1R-7B (`MJ/SP = .999`, `M2/SP = .980`, `r4386`), beats GGA+PW's head order on Qwen3.5-4B (`W/G = 1.323` at 4K .50, `1.109` at 8K .50 on puzzles, `r4252`), Nemotron-3-Nano-4B (`S2/G2 = .779–.893`, `r4250`/`r4258`), and H1R (`SP/G2 = .709` nearest, `SC/GC = .775` stochastic, `r4340`/`r4721`), and cuts KL 3–5× below equal-codec PM-KVQ on GGA+PW 4/5/6b within rival reach (`r4197`, `r4721`).
- **Answers are confounded or reach-only.** On Qwen main tasks (step 361, every-write in all arms), ended texts are ~100% right; X's lead (+10.8/+12.2 at N4/N8 .50) is reach, and X trails PM-KVQ on GGA+PW 5b at N4 .60 (-2.0) and inside rival reach at N4 .50 (-5.8). On Qwen 720-line counters (`r4466`, `r4467`), G beats all four PM-KVQ rivals (+5.5 to +10.0 at .50; +3.0 common lines), **but** G folds once in 9 writes while rivals encode every write.
- **No non-published Contribution 2 exists.** Periodic folding (PACE/LeapQuant/ReplaySSM), Hadamard rotation (LinQuant/LoReS), and stochastic rounding (SR: 2611.01864, 2612.29580) are published; variable `(bits, slots)` was retired for content (`Q - G = +0.05`, `r4072`); per-head SR/RTN choice failed (`SB/SS = 1.054`, `r4721`).
- **Unexplained:** (a) whether G's content lead on counters survives when rivals share fold-once-in-9; (b) why SR slashes KL on H1R (`.067–.846`) yet worsens Nemotron at 4/3 bit (`2.24×`/`1.23×`).

---

### 2. Cause of What Stands in the Way

Two competing causes explain G's +5.5 (+3.0 common-line) counter lead (`r4466`):
- **H1 (Allocation gain):** Gradual state+KV lowering preserves 4/3-bit KV longer, avoiding early 2-bit KV recall errors (+7.8/100 over 32 lines back, `r3570`). Predicts G still beats matched-write rivals by ≥ +2.0 right-line points overall and ≥ +1.5 on common lines.
- **H2 (Write-rule confound):** Every-write rounding broke format in 72–82% of rival texts vs. 8–9% for G (`r3926`, `r4427`). Giving rivals fold-once-in-9 should lift them by ~+3.8 points (matching `G - X = +3.8` in `r3926`), shrinking G's lead to < +2.0 and ~0 on common lines.

**Best supported:** H2 likely accounts for roughly half of the +5.5 gap, leaving H1 borderline (~+1.7 to +3.0). On matched 420-line counters (`r3584`), X beat H by +11.1, so H1 is not dead—making a direct test decisive.

For SR vs. RTN across models, the best-supported cause is a **bias–variance trade-off**: RTN's one-sided error accumulates coherently in H1R's deep slow-decay heads (56 heads hold 90% of error, `r4495`), whereas in Nemotron 3 fast-decay early-layer heads dominate (`r4515`, E-0186 `r22`), where SR's higher per-fold variance doubles KL at 4 bit. Because both roundings are published, explaining this does not yield a new quantizer.

---

### 3. What Follows and the ONE Test to Run First

**Align all arms to the same write rule:** fold once in 9 writes (0 extra bytes over PW-8, 2.8× faster writes, lower KL on all four hybrids) for content comparisons, and keep every-write aligned in step 361's main table.

**ONE test to run first (~3 GPU-h, `owed 1`):** Run the four PM-KVQ rivals (`N`: 8-bit state; `A, H, I`: GGA+PW 4/5/6b) on the exact same 100 Qwen3.5-4B 720-line counter texts at cap `.50`, exact prompt, fast step-346 engine, **with fold-once-in-9** (identical state write kernel to `G`), and compare paired against `G` (`47.6%`, `r4466`). No new constants: reuse `G`'s exact fold period (9) and `N/A/H/I`'s exact plans from `r4466`.

**M and U (`gap.md`):**
- **M = +2.0 percentage points** of right lines over `max(N_f, A_f, H_f, I_f)` (simultaneous 95% CI > 0).
- **U = +5.5 points** (CI upper 8.0) from `r4466` (`G = 47.6%`, `I = 42.1%`, since giving `I` fold-once-in-9 cannot worsen it below 42.1%; `G - X = +3.8` in `r3926` puts the expected residual near +1.7). By contrast, for improving `G` itself on counters, `U = EE - G = +3.10` total and `C8 - G = +1.72` for cuts (`r4432`, 300 texts)—below M for cuts, closing further counter-score tuning.

**Kill rule and next steps:**
- **Pass (`G - best_rival ≥ +2.0`, sim. CI > 0):** Contribution 1 is proven in content accuracy at matched codec. Immediately finish the rebuilt baselines (`owed 49, 50`) and physical peak-memory check (`owed 2, 12`).
- **Kill (`< +2.0` or CI ≤ 0):** Counter content lead was a write-rule confound; our verified answer advantage is reach-only plus cross-model KL. Stop claiming content gains on Qwen and pause before spending the remaining ~185 GPU-h.

---

### 4. What NOT to Do Now, Wrong Decisions, and `owed.md`

- **Do NOT run Falcon-H1R-7B free-generation answers** (`owed 30, 33`): 3-pt power needs ~22 seeds (`r4377`), exceeding our 188 GPU-h budget.
- **Do NOT tune more state codecs or counter prices** (`owed 5, 8, 13, 19, 45`): `SB` lost (`1.054`), `(bits, slots)` retired (`+0.05`), and counter cuts have `U = 1.72 < M`.
- **Earlier wrong decisions:** (1) Comparing `G` (fold-once-in-9) against every-write rivals on counters (`r4404`, `r4466`) confounded codec with allocator; (2) running 1-seed H1R answers (`step 328`) without checking sampling variance or pre-cut batch divergence (`r4369`); (3) spending budget on per-head codec selection (`SB`, `Q`) instead of closing baseline alignment.
- **`owed.md` triage:** *Before/with this test:* 1 (this test), 49 & 50 (user-ordered baseline rebuilds, `.50` unaffected), 2 & 12 & 43 & 47 (measured peak, code parity, reach split before final claims), 22 (read QBitDelta/FisherQuant in full). *Lost reason:* 5, 8, 13, 19, 26, 30, 33, 34, 35, 45. *Defer:* 25, 44, 46, 48.

---

### 5. Prior Work and Question for the User

**Nearest published work (`near.md` + live web):**
- **PM-KVQ (2505.18610):** progressive KV lowering with layer sensitivity + IP; no recurrent state or joint queue.
- **2611.38968:** static uniform `(b_kv, b_s)` grid; no dynamic lowering or per-head allocation.
- **GGA+PW (2610.39931):** static per-head state DP via single-step Eq. 8; no KV, no stored-path recursion.
- **FisherQuant (2612.33476, web):** trajectory-centered Fisher for reasoning weights; no cache/state recursion (`FQ` lost 38–49% KL to `SP`).
- **QBitDelta (web):** static query/retention-aware GDN checkpoint bits; no dynamic KV+state lowering.

**Strongest existing method on file:** PM-KVQ (layer sensitivity + IP) on fixed GGA+PW 5-bit state (`H`), plus 2611.38968 + PW (`S`). Both are in our comparison, and finishing their faithful rebuild (`owed 49, 50`) plus write-rule alignment (`owed 1`) comes first so no claim rests on a handicapped baseline.

**Question for the user:** With 188 GPU-hours left and every state-codec gain so far coming from published methods, should we spend the remaining budget locking Contribution 1 (stored-path score + dynamic joint queue) against the rebuilt, write-rule-matched baselines and measured peak memory, or approve more budget to search for a new state quantizer (Contribution 2)?

Requirements:
- 2026-12-24 ("정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥"): kept dynamic joint KV+state lowering under a fixed cap as the sole target.
- 2026-12-28 ("우리만의 기여점을 계속 찾아서 테스트 해야함 지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임"): separated reach from content and prioritized matched-codec content testing (`owed 1`) over more reach-only runs.
- 2026-12-29 ("망각을 잘해서 정확도를 올리는건 원본에도 해당하는 거라 분배랑은 상관 없고"): excluded forgetting/early-ending gains and rejected crediting every-write's shorter puzzles on Qwen main tasks.
- 2026-12-29 ("토큰 단위는 지금 규려할게 아니라니까"): kept units at state head and KV head's K/V only.
- 2026-12-30 ("일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3. 다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점"): evaluated progress strictly against Contributions 1 and 2, flagging that Contribution 2 has no non-published method yet.
- 2026-12-31 ("다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임"): evaluated score and codec generality across Qwen3.5-4B, Nemotron-3-Nano-4B, and Falcon-H1R-7B.
- 2026-12-31 20:35 ("2611.38968의 상태 코드 대신 GGA+PW 코드를 씀 <- 이거 처리했나? PM-KVQ의 층별 민감도와 정수계획이 없고 전 층이 똑같이 내려감... 상태 반올림: 우리는 9번 쓸 때 1번, 비교 대상은 매번 <- 이건 뭐에 맞춰서 하는게 맞지?"): answered the write-rule alignment directly (fold once in 9 for all arms on counters), made matched-write counters (`owed 1`) the first test, and kept `owed 49, 50` mandatory before final claims.

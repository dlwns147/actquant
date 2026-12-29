### 1. Room Bound and Competing Explanations

At the fixed unit level (one state head; one KV head’s K or V), measured ceilings show **no meaningful room left** on maths/puzzles (`.50`, `.60`) or counters (`.60`):
- **Maths/puzzles:** Evaluating X’s `.80` arm at the `.50`/`.60` byte walls gives `+1.5 / +3.2 / -3.2` pp (`.50`, N4/N8/N16) and `+1.0 / +1.5 / -1.2` pp (`.60`), with no CI above 0 (step 257). X’s `.50` texts are not longer than `.80` (`1.003 / .997 / .975`, step 258), ended texts are 95–100% right, and every lowering order hits the exact same `.50` byte wall at the same token.
- **Counters `.60`:** X reaches **70.6%**, identical to nothing cut (**70.6%**, 0.0 pp room).
- **Counters `.50`:** The only open gap is **7.3 pp** (X **63.3%** vs nothing cut **70.6%**).

Three explanations compete for X’s 7.3 pp loss on counters at `.50`:
1. **Within-K / within-V ranking error:** X chooses the wrong KV heads to keep at 3 bit. *Prediction:* re-ranking KV heads inside K and V recovers most of the 7.3 pp. *Refuted:* shuffling KV within K and within V loses only 1.6 pp at `.50` (61.7 vs 63.3, step 273), and X’s last 7 KV units (0.69 recall KL left) already beat 7 units empirically selected on other texts (0.94, step 274).
2. **Global KV-vs-state scale mismatch:** X under-prices all KV cuts relative to state. *Prediction:* scaling all KV prices up improves counters `.50`. *Refuted:* multiplying KV prices by 4× or 8× drops counters to 60.4% and 58.3% (step 273) because protecting KV 4→3 forces state down to 3–4 bit early, causing omitted lines.
3. **Operating-point non-additivity at the KV 3→2 cliff + K/V asymmetry (best supported):** X computes every unit’s price $p_u(w\!\to\!w') = \frac{1}{2}\max(\overline{I}_u, \overline{S_u^2})$ independently from the 4-bit KV / exact-state base, and greedily minimizes $p_u / \Delta B_u(t)$. For state heads this is near-additive (power 0.98, step 236a; beats joint refits, steps 240b/243). For KV, step 274 refutes additivity: single-unit KV effects sum to **6×** the joint 2-bit effect; keeping 32 K at 3 bit leaves **0.25** recall KL vs **0.75** for 32 V; and X’s excess recall errors jump from **+1.0** per 100 (≥8 KV units >2 bit) to **+3.6** (1–7) and **+4.3** (0). Because X’s static 4-bit-base price never rises as remaining 3-bit K heads run out—while $\Delta B_{kv}(t)=t\,\delta b$ grows with $t$ so $p_{kv}(3\!\to\!2)/(t\,\delta b)$ shrinks as $1/t$—X strips the last K heads to 2 bit too early. Step 273 never separated KV 4→3 (nearly lossless: all 64 at 3 bit leaves 0.12 KL) and V 3→2 from late K 3→2.

**Still unexplained:** Whether late state cuts can fund ≥8–16 K units at 3 bit through tokens 4,500–7,000 at `.50` without re-triggering line drops (at token 7,000, total headroom above all-2-bit is only ~2 MB, or ~9 KV units at 3 bit).

---

### 2. Proposed Change: Stage-Conditioned Marginal KV 3→2 Pricing

Keep X’s state prices, X’s KV `4→3` prices, and X’s exact runtime queue rule $\arg\min\, p_u / \Delta B_u(t)$ (do not add time-left weighting, which lost +4.1% KL in step 243). Replace only the static KV `3→2` prices with **stage-conditioned marginal prices** calibrated on the same 32 calibration texts (no hand-set multipliers):
1. Order the 64 KV `3→2` cuts by X’s initial price into $G=4$ equal stages of 16 units (no tuned threshold).
2. At stage $g \in \{0,1,2,3\}$, set the first $16g$ KV units to 2 bit and the remaining $64-16g$ KV units to 3 bit (starting from all-3-bit KV, KL 0.12—not a collapsed 2-bit base), with state at X’s matched mean width for that memory point. Recompute $p_u^{(g)}(3\!\to\!2) = \frac{1}{2}\max(\overline{I}_u, \overline{S_u^2})$ for the remaining KV units.
3. At runtime, whenever the count of 2-bit KV units reaches $16g$, switch the queue’s remaining KV `3→2` prices to $p_u^{(g)}(3\!\to\!2)$. KV `4→3` and V `3→2` still drop early (protecting state early), while surviving K `3→2` prices rise naturally as KV redundancy vanishes.

- **Cheapest decisive test & kill rule:**
  - *Probe (<1 GPU-h):* Compute $p_u^{(3)}/p_u^{(0)}$ on the 32 calibration texts for the last 16 KV units. **Kill if** the median ratio for K units is $< 1.5$ (first-order Fisher misses the cliff even at the compressed operating point).
  - *Accuracy (~2 GPU-h):* Counters `.50` (100 texts) + N8 `.50` maths/puzzles guard. **Kill if** counters `.50` upper 95% CI vs X is $< +2.0$ pp or N8 `.50` drops $> 2.0$ pp.
- **Forecast:** Counters `.50` **+2.0 to +4.0 pp** (63.3% → 65.3–67.3%), from step 274’s +2.6 to +3.3 recall-error jump below 8 KV units and the 7.3 pp ceiling, discounted by the ~2 MB late headroom. Maths/puzzles `.50`/`.60` and counters `.60`: **0 ± 1.5 pp**.

---

### 3. Record Check, What Else Inside Limits, and Nearest Published Work

- **Quote vs `facts.md`:** `facts.md` bans forgetting unconditionally, whereas the latest user quote (12-29 15:2x) allows forgetting if it helps long-output tasks generally with its trade-off weighed. Step 268 (`-21.2` pp on counters) empirically rules it out anyway.
- **What else inside user limits can move maths/puzzles `.50`:** Since ordering is at ceiling (step 257), only lowering the **2-bit resident byte floor** moves the `.50` wall (worth up to 5–9 pp from `.50`→`.60` reach). Under G-97 (hardware-friendly codec changes at equal/lower bytes), compressing the 2,112 B/head PW-queue+scale overhead (28% of a 2-bit state head) without dropping PW (which failed in step 207) remains open.
- **Nearest published work:** **PM-KVQ** (arXiv:2505.18610) lowers KV progressively during decode but uses static clean-base sensitivities and no recurrent state; **KVTuner** (arXiv:2502.04420) exploits K>V asymmetry offline per layer, not per KV head dynamically with state; **arXiv:2611.38968** does static uniform KV+state splits with 16-bit error feedback, not dynamic per-head operating-point marginal pricing.

Requirements:
- 2026-12-29 23:41 ("토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까"): units remain one state head and one KV head's K or V; no token-position or KV-block rule is proposed.
- 2026-12-27 19:33 & 19:35 ("계속 뭔가를 묶으려고 하는데...", "kv 는 헤드단위로 안하나?"): no head grouping in the decision; per-unit prices for all 768 state heads and 64 KV units.
- G-57 (2026-12-17 13:1x, "2비트 기준 모델을 쓰지말라니까?"): stage-conditioned KV 3→2 pricing starts from the 3-bit KV operating point (KL 0.12) and updates along X's lowering path, never from an all-2-bit base.
- G-89 (2026-12-18 20:5x) & 2026-12-28 21:44 ("정답률을 직접 사용하는방법이잖아"): prices use only calibration-text Fisher/log-prob statistics, zero accuracy labels.
- 2026-12-26 02:44 & 2026-12-28 08:57 ("출력을 끝내지 못한다 자체로...", "일단 휴리스틱은 좀 치우고"): no termination-based score and no hand-set multipliers.
- 2026-12-29 15:2x ("망각이 긴 출력 태스크에서 의미가 있으면 고려해도 됨", "trade off도 고려"): noted as superseding the unconditional ban, and excluded because step 268 loses 21.2 pp on counters.
- 2026-12-29 17:00 ("더 나은 점수, 방법, 해결책을 찾는게 목표"): targets a measured gain over X on counters `.50` with a hard kill rule.
- G-97 (2026-12-19 23:3x, "저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨"): grounds the remaining open lever (2-bit state metadata footprint) for moving the `.50` maths/puzzles wall.

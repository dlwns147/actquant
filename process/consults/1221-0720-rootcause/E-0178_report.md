# E-0178: trial of idea cycle 1220-1342-G_80-S1 (B1 projected error growth, B2 decision-boundary exposure width costs)

status: launched (p1)

## 12-20 16:5x PoC change (user G-110/G-111)
User: "일단 16K 토큰 생산이 제일 큰 병목 같은데? PoC 수준이 아니잖아 이건" / "바꾸라고". Cap kept (check on 116 old MATH arm pairs: 8K cap only 0.87 sign agreement with 16K, 4K 0.70; process/notes/capcut_1220.py). Scoring after the frozen held-out check is cut to a PoC: HX1017 + each distinct model allocation (B1, B2; arms identical to HX1017 or each other dropped), quad, 200 MATH items stratified by length bin from the E-0169 dev panel, one seed 162001 (~0.5 GPU-h per arm, workers on free gs15 GPUs 0-7). Resolves ~10 pp differences only; full 8-role panel only for a PoC winner. Code: mkpoc178.py, qpoc178.sh, poc178.sh, cmppoc178.py; log /SSD/actquant_rloop/E-0178/logs/poc178.log. Not done yet: B1 vs the engine's own packed state (Codex 16:1x) -- read before any claim.
- 18:45 held t9 capture failed in vLLM warm-up (illegal memory access, MML 10240; t0-t8 fine). resume178.sh relaunched on GPU 0 from t9 (retry as is, then CAP178_MML=11264 override added to cap178.py; MML only sizes the block table) -> t10, t11, B2 held, heldcheck, then the PoC. Lost ~5 min.
- 19:4x resume178 ran t9b (MML 11264) and t10 ok, then t11 (T 9456, MML 10240) hit the same warm-up crash: resume178b.sh runs t11 at MML 11264 -> B2 held -> heldcheck -> PoC. Lost ~40 min (the watcher read chain178.log, whose resume lines were missing; events are in jobs_remote.jsonl).
- 20:3x held-out exchange check (results/heldcheck178.json; truth = held-out B1 replay price delta, 6 held traces): all 3 frozen exchanges sign-agree for B1 and Eq. 8;
  panel of 2,700 same-layer HX1017 pairs: B1 fit 95.3 %, flat mean 95.6 %, Eq. 8 88.8 %. Reading: replay prices are stable across traces, and B1's
  endpoint extrapolation adds nothing over the flat mean; this checks the replay error itself, not exits or accuracy. PoC launched 20:36 (4 arms: hx, b1, b2, c2dp).

## 12-20 20:56 PoC result (200 MATH stratified, seed 162001, quad/PW, K3, 6,998,368 B, cap 16384; paired 95% bootstrap over items)
| arm | acc | cap | vs HX1017 |
|---|---|---|---|
| HX1017 (control, fresh) | 80.5 | 15.5 | |
| B2 (flat readout error x per-layer boundary sensitivity S_l) | 87.5 | 10.0 | +7.0 [+2.0, +12.0] |
| C2DP (E-0179 C2, quad pricing) | 63.5 | 35.5 | -17.0 [-23.0, -10.5] |
| B1 (endpoint growth; B1c flat = B2c is nearly the same plan) | 23.5 | 76.0 | -57.0 [-64.0, -50.0] |
Histograms (2/3/4/6/8): HX 421/163/98/68/18; B2 539/87/35/52/55; B1 379/265/51/25/48; C2DP 443/175/66/40/44. So the 2-bit count does not explain it
(B2 has the most 2-bit heads and is best); B2 vs its control (unit sensitivity = B1c ~ B1) = +64 pp: the per-layer boundary sensitivity is what matters. [UNVERIFIED (review 1221-0345 F4, DEC-1221-a): B2c = B1c, not B1; B1 vs B2c width vectors not yet compared]
C2DP: the ordering gate (E-0179) did not carry to a DP plan far from the 16 screened plans (extrapolation). PoC level: 1 seed, MATH only.
Confirmation launched 20:57 (conf178.sh): HX1017 vs B2, 730 other MATH + 546 Zebra x 2 seeds, gs15 GPUs 0-7.

## 12-20 21:27 confirmation (conf178.sh; 730 MATH not in the PoC + 546 Zebra, seeds 162001/162002, quad/PW, K3, 6,998,368 B; paired by item)
- MATH: B2 84.5 vs HX1017 78.3: +6.2 pp [+4.0, +8.4] (730 items), cap 12.0 vs 15.7.
- ZebraLogic: B2 24.2 vs HX1017 85.9: -61.7 pp [-64.8, -58.5], cap 21.5 vs 12.3; finished accuracy 30.8 % vs 97.9 %.
- Cause read from outputs: 435 of B2's 593 wrong finished Zebra answers drop the required "solution" object (reasoning text only, often correct
  reasoning); HX1017: 2 of 20. So B2 loses prompt-format/instruction retention; MATH's boxed habit is unaffected. Plus 158 other wrong vs 18.
- Verdict: B2 not adoptable. Lesson: B2's layer sensitivity S_l came from teacher-forced reasoning-token boundaries on non-benchmark reasoning
  traces; it cannot see heads that keep prompt instructions over thousands of tokens and starved them (539 heads at 2 bit). A state cost needs a
  prompt-retention term (heads whose error changes the use of prompt-specified structure), measured benchmark-free.
- Check next: E-0177 d7q Zebra finished accuracy 98.3 -> 84.7 may be the same format loss.

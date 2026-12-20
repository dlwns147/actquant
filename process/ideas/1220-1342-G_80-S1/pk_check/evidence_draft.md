# Evidence sheet for G-80 S1 (plan 1220-1342-G_80)

Paths are under `/login2-data/leesangjun/SJ/actquant/rloop` unless they are bare filenames. Where a number is not on record, I write `unknown`.

## 1. Goal

- **The user's words.**
  - G-80 (12-18 04:1x): "단기적으로는 state 및 KV mixed precision 이 각각에서 기존 최신 최선 연구보다 좋은 모델링을 얻는 거임".
  - G-81 (12-18 04:1x): "그 단기적인 목표로 state mixed precision 모델링이 기존 최신 최선 연구보다 더 좋게 나오는 거고". The state model comes first and KV second.
  - G-107 (12-20): "그니까 그냥 기존 비트 분배에 디더만 갖다박은거잖아 왜 진전이 없냐고".
  - G-108 (12-20): "아 코덱스랑 논의하셈 그리고 왜 쓸데없는 거에 집중을 해서 진전을 못만들어내는 거지? 같이 논의해서 템플릿 문제면 이슈에 올려라".
  - Source: `process/ideas/1220-1342-G_80-S1/pk_evidence/user_words.md`.
- **Deliverable** (`goal_card.md`).
  - The deliverable is our own benchmark-free width cost for the recurrent state, then one for attention KV.
  - A method of our own is required.
  - Accuracy is the verdict only. It never defines, fits or calibrates the cost (G-89, D-151).
  - An existing allocation plus an existing codec (HX1017 + quad) is not progress on the model (G-107, G-108).
  - A codec change is allowed at equal bits if it is hardware-friendly (G-97).
- **Final score.** Generated accuracy on MATH and ZebraLogic, with a 16,384-token cap and two seeds, at equal bytes.
  - Long input (RULER-hard) is deferred by the user (G-99) and read as "not measured".
- **Budget and constraints.**
  - Equal state bytes: 6,998,368 B at 4.45 bits per value, with seed metadata included (consult `process/consults/1220-1345/answer.md`).
  - Fixed setup: Qwen3.5-4B, AWQ W4, K3 KIVI g128, PW-S8 queue, real 128-token chunk path.
  - Scoring rules: capped generations count as wrong. Plans and forecasts are frozen before fresh items are opened (D-152).
  - Packed engine of at least 6,000 tok/s per RTX PRO 6000 (D-151).
  - A maximum of 64 GPU-h per experiment (CHARTER §5).
  - Dropped by the user or by decisions (`goal_card.md`):
    - stride-1 costs and costs from a 2-bit base;
    - head groups;
    - gradient costs as our method;
    - JSD as the required score;
    - K4 response, first-power price, norm bound, rank-1 carry and fixed dither.
  - Process rule: no proposal or decision from the PI alone (D-152).
- **Plan step** (`goal.md`).
  - Blind PI, Codex and Gemini derive per-head width costs that address the unexplained allocation reversal under actual quad/PW.
  - The derivation needs stated assumptions, computational cost, reduction checks against GGA/PACE/STEP, and a real equal-byte exchange with a different ordering.
  - One trial checks the predicted exchanges on held-out calibration replay.
  - It then scores frozen DP allocations against G7, DB7, HX1017 and R6 with identical quad/PW at 6,998,368 B.
  - Audit seed metadata, the oracle and fresh E-0172 manifests first.

## 2. Strongest existing method, run faithfully here

**Observed best: HX1017 widths + quad dither.** It scored 77.80% MATH and 85.90% ZebraLogic.
- Units: percent accuracy over 930 MATH items and 546 ZebraLogic items, two seeds each, capped = wrong.
- The paired SE against HX1017 with nearest rounding (66.24 / 78.21) is 1.18 pp on MATH and 1.12 pp on ZebraLogic.
- Source: `experiments/E-0173/results/probes/p4.md` and `experiments/E-0173/results/p3/ana_p4.json`.
- This is an existing allocation plus an existing codec. It is a development score, with no fresh confirmation.
- Quad costs throughput: 2,456 tok/s against 3,304 for nearest (−26%), one 300 s window, no uncertainty. Both miss 6,000.

**Strongest published state method, run here: GGA+PW's allocation (G7) at 4.45 bits.** It scored 25.43% MATH and 29.12% ZebraLogic (`process/readings/E-0168-p4/reading.md`). On the E-0169 manifests it scored 26.99 / 19.78 (E-0169-p5 reading).
- DB7 (the DP over Eq. 8 costs) beat G7 by 25.16 ± 1.27 pp MATH and 48.63 ± 1.79 pp ZebraLogic (E-0169-p5 reading).
- DB7 (53.2 / 66.8, fresh set 52.2 / 68.4) is the "rival" in `goal_card.md`. DB7 + quad on the same manifests scored 68.44 / 70.70 (E-0170 fin reading).
- STEP+PW at 5.79 bits was 12.50 pp below the Eq. 8 DP on MATH (E-0156-p3 reading).

**Not run:**
- The published Weyl dither (2609.39185) and plain stochastic rounding at HX1017 widths (E-0175). Its launcher is waiting for GPU 6 and nothing is scored (`experiments/E-0175/report.md`).
- PACE-4/8 at 4.45 bits and the equal-peak packed contest, which are unverified.
- SR-q and B2 (my own remedies) failed the replay gate. Their relative state error at t=63 was 1.175 and 1.183, against 0.316 for nearest. No accuracy rows exist (E-0173 p4).

## 3. Deficit

- **Against the fp32-state reference on the same manifests: `unknown`.**
  - The A0 arm (fp32 state, bf16 KV) on the E-0169/E-0172 manifests has never been scored.
  - E-0176 arm a4 is running on a different panel (360 MATH + 183 ZebraLogic). It is a causal restore test, not this contest.
- **Nearest older reference, different items (E-0156 p3).**
  - W4/K3 with fp32 state scored 75.21 / 90.00.
  - Eq. 8 DP at 4.45 bits was 30.62 ± 3.26 pp (MATH) and 67.08 ± 3.08 pp (ZebraLogic) below it.
  - At 5.79 bits the DP was 1.25 pp below it on both tasks, with SE 1.86 and 1.38. Only the low-rate gaps were resolved.
  - These are not the same items as the 77.8 / 85.9 score, so no paired deficit follows from them.
- **What the reference has that we may not use:**
  - fp32 state, which costs far more than 4.45 bits per value;
  - bf16 weights and KV in the original model;
  - teacher outputs, which are hindsight. B1's JS teacher was the bf16 model.
- **Gain at equal bytes (descriptive, all on 6,998,368 B-class plans, development sets):**
  - DB7 over G7: +25.16 / +48.63 pp (E-0169 p5).
  - HX1017 over DB7: +14.09 ± 1.13 MATH and +9.80 ± 1.37 ZebraLogic (E-0169 p5).
  - Quad over nearest at HX1017 widths: +11.56 ± 1.18 and +7.69 ± 1.12 (E-0173 p4).
  - Quad over nearest at DB7 widths: +16.29 ± 1.15 MATH, and +2.29 ± 1.61 on ZebraLogic (not resolved) (E-0170 fin).
  - The interaction between width and codec has no paired SE.
  - Byte caveat: p4 reports 6,997,760 engine B against 6,997,856 expected, a 96 B gap. The earlier E-0170 plan was 32 bits over its cap.
- **Oracle and ceiling.**
  - Making every DB7 capped generation correct would add at most +46.45 / +29.85 pp. For HX1017 the cap-only bound is +31.67 / +20.15, and for HX1017+quad it is +16.13 / +12.27 (E-0173-p4 reading). These bounds assume finished answers stay fixed.
  - How much a state or KV restore can recover is `unknown`. E-0176 measures it.
  - Known ceiling excluding a useful gain: `none known`.
- **Paired-SE closeness.** HX1017 and R6 differ by −0.98 pp in missing closes, SE 0.80, on calibration prompts (E-0172 p1). No generated-accuracy comparison exists for R6.

## 4. Raw cases

- **Reference outputs do not exist.** Reference-versus-method pairs cannot be drawn, because no A0 rows exist on the manifests.
- **Closest available pairs.** E-0173 p4 stores nearest versus quad rows per item and seed in `experiments/E-0173/results/p3/ana_p4.json` (`paired_12_discordant`).
  - Rule: the first 12 discordant MATH items in item order. They are all algebra, so the draw is not random.
  - Value is the two-seed mean (1 = both right, 0.5 = one seed). Cap is the mean cap flag.
  - Only value, cap and token counts are recorded. No output text is in the sheet. Text sits in `results/p3/score/quad_math_*.jsonl.gz` and `results/p3/nearest/pu_HX1017_*.jsonl` (no text there).

| item | nearest value / cap | quad value / cap |
|---|---|---|
| algebra/1003 | 0 / 1 | 1 / 0 |
| algebra/102 | 0 / 1 | 1 / 0 |
| algebra/1037 | 0.5 / 0.5 | 1 / 0 |
| algebra/1044 | 1 / 0 | 0.5 / 0 |
| algebra/105 | 1 / 0 | 0.5 / 0 |
| algebra/1091 | 0.5 / 0.5 | 1 / 0 |
| algebra/1095 | 0 / 1 | 1 / 0 |
| algebra/1107 | 0 / 1 | 0.5 / 0.5 |
| algebra/1132 | 0.5 / 0.5 | 1 / 0 |
| algebra/1137 | 0.5 / 0.5 | 1 / 0 |
| algebra/1144 | 0 / 1 | 1 / 0 |
| algebra/1186 | 0.5 / 0.5 | 1 / 0 |

- All ids are prefixed `mathtrain|`. In 10 of the 12 the nearest loser capped. In algebra/1044 and algebra/105 nearest won and quad lost with no cap.
- Example row, seed 162001, algebra/1003 (`pu_*_math_s162001_b0.jsonl`, both under `experiments/E-0173/results/p3/`): nearest hit the cap with n_gen = 16,384 (wrong), and quad finished with n_gen = 3,753 (right). The input has 59 tokens.
- **Full-population counts.**
  - MATH: quad right and nearest wrong in 247 cells, the reverse in 90. Of the 90, 59 are cells where quad finished with a wrong answer.
  - ZebraLogic: 89 versus 22 cells.
- **Older pair sets.**
  - `process/readings/E-0168-p4/results/pairs12.md` has 12 pairs of DB7, A1, B1 and sham. 11 of the 12 comparisons have a capped loser.
  - E-0169 p5 has 12 selected discordant pairs with a capped loser, repeating items.
  - Neither is a G7/DB7/HX1017 versus A0 pair.

## 5. Where the loss sits

- **Cap versus finished accuracy** (E-0173 p4 and E-0170 fin).

| arm | cap share | accuracy among finished |
|---|---|---|
| MATH, HX1017 nearest | 31.67% | 96.93% |
| MATH, HX1017 + quad | 16.13% | 92.75% |
| ZebraLogic, HX1017 nearest | 20.15% | 97.94% |
| ZebraLogic, HX1017 + quad | 12.27% | 97.91% |

  - MATH finished-accuracy for DB7, quad and iid is 97.39 / 96.00 / 96.13.
  - ZebraLogic finished-accuracy for DB7, quad and iid is 97.52 / 85.68 / 81.90.
  - In the DB7 comparison, quad's finished-but-wrong share rose by 1.45 pp (MATH) and 10.07 pp (ZebraLogic). That offsets about 81% of the ZebraLogic completion gain.
  - On HX1017 widths that ZebraLogic finished-answer loss did not appear.
  - Accuracy = finish probability × accuracy given finish. The conditional accuracy is 96–97% across plans, so most of the spread is in caps (E-0168-p4 reading).
- **MATH length bins** (bins from A0 stopping length, 118 / 581 / 184 / 47 items). HX1017 over DB7 is +11.4 / +15.0 / +14.1 / +8.5 pp with no bin SEs (E-0169-p5 reading). No quad length-bin result exists.
- **ZebraLogic grid size** (the stratum is my reading of the item-id prefix, unchecked against the manifest). Accuracy for nearest versus quad:
  - 3 houses or fewer, n = 332: 92.62 → 97.29, cap 5.87 → 1.51%;
  - 4 houses or more, n = 214: 55.84 → 68.22, cap 42.29 → 28.97%.
- **Part of the system.**
  - A replay of 491 two-bit heads showed quad cut squared state error 21.6–30.1% at writes 255 and 511. At write 63 it rose 0.7–5% (E-0170 fin). Two captures, no SE.
  - HX1017 widths concentrate on layers 10–17 in the E-0172 pool.
  - The SR-q and B2 error sits in layers 16–22.
  - Eq. 8 costs HX1017 about 2.88 times DB7, yet HX1017 scores higher.
  - The p5 ordering errors over 15 role pairs were 63.3% (Eq. 8), 30.0% (A.md) and 23.3% (rival only) on MATH. On ZebraLogic they were 50.0 / 43.3 / 36.7%.
  - The frozen HX1017 exchange (layer 17 head 16 from 3 to 2 bits, head 27 from 2 to 3 bits) scored +2.69e-3 on its own retained-response price. Eq. 8 opposed it at −3.79e-3. Whole-plan replay showed −31e-6 [−70e-6, +7e-6], so it was unresolved (E-0165 p2).
  - Reaction under dither: Eq. 8 still ranks HX1017 above DB7 as costlier. The exchange order under actual quad is not measured.
- **Seed and flat factors.**
  - Retrieval is flat on the old RULER-hard checks: G7, DB7, A1, sham and B1 scored 91.17–91.33% (E-0168 p4). This is now deferred.
  - A1/B1 vs DB7 on RULER: +0.05 and −0.12 pp.
  - Throughput is flat across plans: DB7 3,996 and G7 4,679 tok/s, device peaks near 91 GiB.
- **Not on record:** a per-task split of KV versus state causes. E-0176 is running its 2×2 restore (state/KV × DB7/fp32/bf16). No result is out.

## 6. Failed attempts on this deficit

| change | score or result | file |
|---|---|---|
| A1 growth targeting | −1.94 ± 0.98 MATH vs DB7, −1.37 ± 1.22 ZebraLogic. It lost to its sham by −4.46 ± 1.02 on MATH. | E-0168 p4 |
| B1 replay exchange | +1.40 ± 1.01 / +1.74 ± 1.19 vs DB7, unresolved | E-0168 p4 |
| Conditional exit selector, empty-history control | Tied DB7 and HX1017 at 869/1,024 missing exits; Eq. 8 tie-break chose DB7. The forecast was +1.1 / +0.6 and the observed control gain was +14.09 / +9.80. | E-0169 p5 |
| Rank-1 carry | Cut lost-write energy 44.6% against a 50% gate. Dropped. | E-0169 p1 |
| HX1017 vs R6 selector | −0.98 pp, SE 0.80, tied. Both are scored on the locked panel. | E-0172 p1 |
| Eq. 8 repriced at K3 | Spearman differences ≈ 0 to +0.045 [+0.005, +0.109] on s0 | E-0144 p2 |
| Kept-response K4 price | Replay gain −0.5% | E-0165 p2 |
| First-power price | no new plan | E-0167 |
| SR-q and B2 | Failed the replay gate. Zero accuracy rows. | E-0173 p4 |
| A1 per-head fork pricing | 164–15,397 GPU-h vs an 18 GPU-h gate. Closed. | E-0174 p5 |
| Whole-plan replay of 21 plans | Spearman 0.715 [0.536, …]. The prior verdict was unresolved. | E-0155 p2 |

**Never explained:**
- Why HX1017 beats DB7 at 2.88 times the Eq. 8 cost (E-0169 p5).
- Why SR-q and B2 diverge. A shared mathematical behaviour and a code defect are both open (E-0173 p4).
- Why quad's ZebraLogic finished-answer loss appears on DB7 widths and not on HX1017 widths.
- Whether state or KV error causes the caps (E-0176, running).
- Why the Eq. 8 ordering flips under dither.
- Consult 1220-1345 names the plan order as the main cause of no model progress. The width path was left behind a conditional A1, and `below_incumbent` closed all four candidates on unmeasured point forecasts. The consult recommends kit issues. I did not check whether the issues were filed.

## 7. Papers

| paper | what it decides, by what objective | reported gain and setting |
|---|---|---|
| **GGA + PW-S8** (2610.39931) | Head width by a gradient-adjoint cost, Eq. 8, with a two-stage global DP and FP16 pivots. Objective: C(u,b) = (2N_u)^-1 Σ_t ‖G^wb ⊙ ΔS‖²_F. Codec: pure-write window. | Qwen3.5-4B seven-task macro 69.83 vs 63.67 (STEP@4+PW-S8) at 5.784 vs 5.790 bits. 9B: 78.63 vs 70.02. Limits: diagonal single-write costs, no cross-write terms, offline gradient (`process/frontier.md` row 1). |
| **PACE** (2610.29545) | Rounds the state every dP tokens. Heads are ranked by retained error e_h/(1−a_h^{2dP}), and a quarter get 8 bits. | Qwen3.5-4B at 6.44 b: 62.6 vs 58.2 MATH-500, 100 vs 100 RULER-32K, 88.7 vs 89.0 GSM8K. Limits: decay only, thinking off, 1,024-token cap (row 2). |
| **Weyl dither** (2609.39185) | Rounding rule Q_u(x) = s·floor(x/s + u), with u = {o_i + tα}, α ≈ 0.618, o_i fixed per entry. | Beats stochastic rounding in KL in 15/15 settings, from idealized no-decay theory (`process/frontier.md` line 30). Not run on our setting. E-0067 ran it only at 4.75 bits inside PW-S8 on the old engine. |

The recent alternative is the Weyl dither, which is not a width cost.

Related methods, not ranked:
- STEPQuant (2609.38169): E_t = A_t E_{t−1} + ε_t, with lifetime-weighted row costs.
- LoReS (2611.01864): stochastic rounding propagates unbiased errors.
- DAMP (2608.27513).
- LeapQuant (2609.38166).
- Observability Gramian (2609.30950): Γ_i = ρ_i/(C·expm1(2s_i)); this model overestimates gains by 1.7–2.6× under correlated rounding.
- Window-corrected Fisher (2612.12939).
- Lost in Rounding (2611.12127): changing only bf16 rounding on Qwen3.5-9B restored math 70.8% → 85.6%.

I read all of these through `process/frontier.md` (rows 1–9 and lines 30–31). I did not open the papers.

## 8. Frozen before anyone invents

- **Smallest useful gain: +2.5 pp on both MATH and ZebraLogic** over the incumbent.
  - Source: E-0170 fin brief (reading E-0170-fin) and the E-0173 p4 margin.
  - E-0168 used +4 pp.
  - Reason: an 11.6 pp gain on development items needs a confirmed margin well above noise.
  - The frozen reading names the incumbent as nearest HX1017. With quad adopted as the control, the bar for G-80 is "beat HX1017 + quad" (`goal_card.md`).
- **Development units.**
  - MATH 930 fresh items and ZebraLogic 546 puzzles (E-0169 manifests, seeds 162001/162002). They are already scored for G7, DB7, HX1017, SHAM, RS and A1c, and for HX1017+quad, so they are development data (E-0169 p5, E-0173 p4).
  - 512 DeepScaleR calibration prompts × two seeds (E-0172 p1) for held-out replay checks.
  - The E-0176 panel (360 MATH + 183 ZebraLogic) is consumed by its restore test.
- **Reserved, nobody has read them.** The E-0172 manifests: 441 MATH items and 546 ZebraLogic puzzles (`experiments/E-0172/results/probes/p1.md`).
  - The freshness audit gave `all_fresh: true` against 98 files and 7,138 used ids.
  - The MATH pool is used up, so MATH cannot be larger than 441.
  - The E-0176 panel items were excluded from E-0172, but E-0176 scored them.
  - I did not check whether anyone has scored the E-0172 manifests since. E-0172's own p2/p3 may have used them, and `experiments/E-0172/report.md` should be checked.
- **Trial budget.**
  - Cost per arm over 1,974 rows (441 + 546 items × 2 seeds): about 2–3 GPU-h at 2,456–3,300 tok/s with about 10K tokens per row. This is my arithmetic. E-0176 projected 7–10 GPU-h for 4,344 rows.
  - E-0172's pool probe used 22.3 GPU-h of a 30 GPU-h allocation (80 runs).
  - Hard caps: 64 GPU-h per experiment, and 18 GPU-h for a pricing stage (E-0174 gate). The user set no total budget.
  - Slurm pools are congested. gs15 GPU races are known (E-0176 p3).
- **Paired SE reachable.** With 441 MATH items × 2 seeds, paired SE scales to about 1.6–1.8 pp from the 930-item figure of 1.13–1.18. That is my scaling, not a measurement. ZebraLogic at 546 items stays at about 1.1–1.4 pp. A 2.5 pp margin would then be about 1.5 SE on MATH, so the trial is underpowered on MATH unless it relies on development units as well.

```evidence
deficit: "unknown on the same items: A0 (fp32 state, bf16 KV) was never scored on the E-0169/E-0172 manifests; best observed HX1017+quad 77.80 / 85.90 (MATH/Zebra, 930/546 items x 2 seeds) vs older W4/K3 fp32-state reference 75.21 / 90.00 on different items (E-0156 p3), difference unknown, paired SE unknown, experiments/E-0173/results/probes/p4.md; process/readings/E-0156-p3/reading.md"
equal_budget_gain: "at 6,998,368 B-class state: DB7 over G7 +25.16 ± 1.27 / +48.63 ± 1.79 pp; HX1017 over DB7 +14.09 ± 1.13 / +9.80 ± 1.37; quad over nearest at HX1017 widths +11.56 ± 1.18 / +7.69 ± 1.12; all development items, process/readings/E-0169-p5/reading.md, experiments/E-0173/results/p3/ana_p4.json"
margin: "+2.5 pp on both tasks (E-0170 fin / E-0173 p4); bar for G-80 = beat HX1017 + quad (77.8 / 85.9) with identical quad/PW at 6,998,368 B, plus predicted exchange order must beat Eq. 8 on held-out replay"
units: "development: 930 MATH + 546 ZebraLogic items x seeds 162001/162002 (E-0169 manifests); 512 DeepScaleR calibration prompts x 2 seeds for replay (E-0172 p1)"
reserved: "E-0172 manifests, 441 MATH + 546 ZebraLogic (all_fresh true, never scored per E-0172 p1; check E-0172 report for later use); E-0176 panel 360 + 183 is consumed by its restore test"
budget: "about 2-3 GPU-h per arm (my arithmetic), 64 GPU-h per-experiment cap, 18 GPU-h cap for a pricing stage; reachable paired SE about 1.6-1.8 pp MATH (441 items, scaled) and about 1.1-1.4 pp Zebra"
ceiling: "none known; cap-only bounds: HX1017 nearest +31.67/+20.15, HX1017+quad +16.13/+12.27, DB7 +46.45/+29.85 pp (E-0173-p4, E-0169-p5 readings); restore ceiling unknown until E-0176"
```

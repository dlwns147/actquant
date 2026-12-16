# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-16 19:2x KST (previous: archive/RESEARCH.pre1216_1920.md)

## Now
- Method in use: none adopted. Dev candidates for D1 (MATH p12 dev, paired SE, matched 480-row jobs; job noise tau ~3.6 pt):
  - State DP vs GGA+PW paper rule (same Eq. 8 cost, calibration, codec, bytes; K3 KV; p50 G/D-head/DG-group): 7 MB 22.9/40.6/27.5; 9.09 MB 73.8/-/78.5 (DG-G +6.5±1.3, 8 seeds); 12 MB 77.1/76.2/78.8 (DG-G +1.8±1.3, 8 seeds); 15 MB 76.0/77.1/73.5; 6 MB all collapse; ~20 MB DG93=G93. Our DP wins where state is scarce (7-12 MB); head vs group granularity flips by budget (p51 head-level w2-JSD running).
  - One-score w2-JSD joint DP (KV + state, actquant wt2 no-chat protocol, 128 contiguous windows, stride 128): AQJ82s beats DG82 +2.6±1.2 (12 seeds, 3 batches +2.3/+2.5/+3.1) at lower measured peak (75.1 vs 77.9 MB). Fails at 72 MB (AQJ72s -7.1±1.75 vs JG72) and 93 MB (-3.1±1.9 vs D93).
- Facts:
  - State score: w2-JSD state DP (AQ82s, K3) = DG82 (-0.6±1.3, 8 seeds), > G82 +4.4±1.7. The earlier "gradient beats JSD" gap was the calibration corpus (MATH-generated vs WikiText), not the score.
  - 4-window actquant loader (search/utils/data.py get_wikitext2_trainenc) -> collapsed plans (p44/p46); 128 windows fix it (p47). Sample size vs contiguity not separated.
  - 72 MB 2x2 (p48, seeds 6-9): JG72 76.9; X72kv (AQJ72s KV + JG72 state) 72.5 (-4.4±1.6); X72st (JG72 KV + AQJ72s state) 72.9 (-4.0±1.9); AQJ72s 69.8. Both components lose ~4 pt, about additive; stride-128 whole JSD saw only the KV part. 3-bit KV floor infeasible at 70.5 MB. A93f3 (AQJ93s + 1.8 MB) 78.1 vs D93 -1.0±1.9.
  - Additivity: unit sums over-predict whole JSD at stride 128 (0.61-0.76), plan-dependent.
  - KV score (p33): JSD KV plan ties uniform K3; Eq. 8 KV plan -6.5±2.0. Raw-gradient joint (p28) collapses; alpha-scaled joint (J72) rests on an uncalibrated alpha.
  - User rules: G-38 differs/same on every comparison; G-42 causes deprioritised; G-44 never propose stride-1 measurement.
- p51 (22:2x): head-level w2-JSD state DP collapses (AH82s 61.3 vs group AQ82s 78.1, -16.9±2.4; joint AHJ82s -15.4±2.4); head costs mostly < 2 SE and sub-additive within groups -> keep group JSD costs. p52 (23:4x, menu {2,3,4,6,8}=B vs {2,4,6,8}=A): 7 MB gradient group B-A +16.0±2.4 (s6-9) and +19.4±2.6 (s10-13, same pipeline), gradient head +6.0±2.0, JSD group +5.6±2.0; 9.09 MB no 3-bit gain (head B-A +2.1±1.8; group B vs DG82 -0.8±1.6); JSD group B at 9.09 MB loses to gradient group B -4.2±1.7. 3-bit pays only where state is scarcest. Running: p54 menu {2,3,4} gradient, p55 JSD head width 3 + menu {2,3,4}, p56 GGA+PW rule with menus {2,3,4} / B (gs15, ETA ~05:00).
- High bits (user 21:1x): accuracy does not separate plans where state is >= 12 MB (6-16 bit region), for gradient or JSD costs alike -> fine high-bit costs are not where the gain is; the decisions that matter are 2 vs 4 bit and which heads leave 2 bit. Consequence: p51 per-head costs need widths 2 and 4 only; 6+ by group cost / simple rule. Menu {2,4,8} test dropped. DEC-1216-l: state menu capped at {2,4,6,8} from now on (max state ~16.6 MB; more bytes go to KV).
- Next: p50 -> state-contest curve; then the 72/93 MB joint failure: state units under-priced at 72 MB too (X72st) -> candidate fixes within stride 128: per-budget recalibration of the KV:state exchange, or a joint plan constrained near the best single split; test vs JG72 / D93 at matched measured peak.
- Math (G-46/47): derivation cak1 VALID after 1 revision (Codex author, Claude review 2; knowledge/derivations.jsonl). Scope: decomposition C=sum c_u+sum x_uv+rho for teacher-forced loss; ranking certified only for KV 3-4 / state 6-8 bit; state 2-4 bit (cliff, 72 MB split) conditional and not identifiable without stride 1 -> chosen by a risk constraint + direct differences, not as an optimum of C; Eq. 8 = Fisher only with model-sampled labels; JSD = C/4 only with teacher = W4; joint DP uses C directly (no alpha); 4.6e-4 vs ideal 1/8 (x272) left as an obligation. Open obligations: eps_safe numeric (from >12 MB matched contrasts), A5 Eq.8 vs Fisher pseudo-label check. To raise with the user: CHARTER Component structure draft.
- Open decisions: DEC-1216-b, -c, -d.

## Queue
- R: G-32/33/34 KV x state cost model (CAK-DP candidate process/pi_candidates/2612161040_cadence_kl.md; its stride-1 tier dropped per G-44).
- E-0137 revision (comparator = best G at <= equal memory; redraw items; e137_math240 is now dev).
- Method-contest prereg for D1 (PM-KVQ / KIVI / GGA+PW at matched measured memory, MATH + ZebraLogic, long-input guardrail).
- Closed (no adoption): lambda picks (E-0124), DP static pick, front ladder, late switch (E-0132 p3), write-merge, compact GDN state (E-0134), eviction (E-0135), length-schedule joint (p9-p11), per-layer K/V mixing at fixed state (p22), cause work for DG82 > DW82 (p29-p42), stride-1 costs (p49, user stop).

## Recent
- 12-16 p33-p48: corpus not score explains state gap; one-score w2-JSD joint wins at 82 MB only; 72 MB loss in both components.
- 12-15 E-0136 p1-p3: per-head state DP beats GGA+PW rule at 7-9 MB (bf16 KV).
- 12-15 user D-117..D-126: joint only, K/V separate, chunked proxy, original teacher, no eviction, state contest.

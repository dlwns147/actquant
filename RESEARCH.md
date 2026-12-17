# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-17 01:5x KST (previous: archive/RESEARCH.pre1217_0150.md)

## Now
- Method in use: none adopted. D1 dev evidence (MATH p12 dev, paired SE, matched 480-row jobs; job noise tau ~3.6 pt; K3 KV unless noted):
  - State DP vs GGA+PW paper rule (same Eq. 8 cost, codec, bytes): 7 MB 40.6 (D head) / 27.5 (DG group) vs G 22.9; 9.09 MB DG-G +6.5±1.3 (8 seeds); 12 MB +1.8±1.3; 15-20 MB tie; 6 MB all collapse. With menu {2,3,4,6,8} (p52): 7 MB gradient group +16.0 / +19.4 (two seed sets), head +6.0; 9.09 MB no gain. GGA rule with menu B at 9.09 MB 73.8 = menu A; ours B -GGA B +4.0..+5.2 (p56). Menu {2,3,4} collapses (p54/p55: 25-28 % at 7 MB; max-4-bit plans 27 % at 8.3 MB): some heads need 6-8 bit. Best state menu so far {2,3,4,6,8}.
  - One-score w2-JSD joint DP (KV + state, 128 contiguous WikiText windows, stride 128): +2.6±1.2 vs DG82 at 82 MB (12 seeds, lower peak 75 vs 78 MB); fails at 72 MB (-7.1±1.75 vs JG72; KV and state parts ~-4 each) and 93 MB (-3.1±1.9).
- Facts: state score = calibration corpus matters, not gradient vs JSD (AQ82s = DG82); head-level JSD costs are noise (p51, p55: 46-87 % under 2 SE, monotone 2>=3>=4 only 58 %) -> group JSD or gradient head costs; unit sums over-predict whole JSD (0.61-0.76); KV JSD plan ties uniform K3, Eq. 8 KV plan -6.5.
- Comparator caveat (12-17): our GGA+PW is a reimplementation (StateQuant port of Eq. 8 + our fq125 codec); p59 (12-17): paper protocol reproduced within CI (AIME GGA 77.3 vs 74.0, HMMT 49.7 vs 57.6; FP32 84.7 / 59.4 vs 86.7 / 63.6; CIs ~±15).
- Math (G-46/47): derivation cak1 VALID after 1 revision (knowledge/derivations.jsonl). Teacher-forced loss = unit costs + cross terms + remainder; ranking certified only for KV 3-4 / state 6-8 bit; state 2-4 bit (cliff, 72 MB split) not identifiable without stride 1 -> risk constraint + direct differences; Eq. 8 = Fisher only with model-sampled labels; JSD = C/4 only with teacher = W4; joint DP uses C directly (no alpha). A5 holds for state group ranking (p57: Eq. 8 vs model-sampled-label Fisher Spearman 0.99; size ratio group-dependent; x272 alpha gap only x8-9 explained). A3 holds for ranking in 128-token decode windows at 2-4 bit (p61: rho 0.89-0.96; sizes off 10-25x). Open: eps_safe numeric, KV side of A5, absolute KV:state scale.
- 12-17 results: state ceiling = 8 bit WITH PW (= fp32; PW worth ~9 pt; 6 bit -4..-8; fp16 no-PW -3) (p60). One-currency joint DP (KV unit JSD + state deployed-cadence JSD, no alpha) 8 seeds: 72 MB -1.4±1.4, 82 MB +1.8±1.2, 93 MB +1.1±1.4 (p62): no loss, no significant win. 9.09 MB ours vs GGA rule pooled 8 seeds head +3.7±1.2, group +2.8±1.3 (p58).
- 12-17 09:5x: JSD-only joint plan (p65: stride-16 group JSD for all 96 groups, no gradient) vs p62, 8 seeds: 72 MB ~-3.3±1.4, 82 MB ~-1.5±1.2, 93 MB ~+0.8±1.3 -> no win, loses where state goes to 2-3 bit. Head-level JSD DP collapses (p64: 7 MB -26/-24, 9.09 MB -33 vs gradient head DP).
- 12-17 11:4x: head plans from our JSD collapse whatever the estimator (p64 single-head 7 MB -26/-24, 9.09 MB -33; p66 bundle regression -25/-22, -42/-38 vs gradient head DP), while group JSD ties (p65): head ranking inside groups is wrong at 2048-token WikiText windows.
- p67 (12-17): longer windows / more windows / stride 32 do not lift single-head JSD gains above noise (random heads median z ~0); direct divergence at the 2-bit base measures re-rounding cascade size (width-independent, layer explains 94-98 %).
- Running: p68 (G-55/G-56: one head quantized, everything else unquantized, reference = same path unquantized so the floor is exactly 0; 768 heads x {2,3,4,6,8}; plans with c_u only and c_u rescaled to p65 group costs; Slurm; accuracy on gs15 after).
- User rules: G-38 differs/same on every comparison; G-42 causes deprioritised; G-44 never propose stride-1 measurement over whole sequences; G-51 never propose stride 1 at all (use other strides, e.g. 16-32).
- To raise with the user: CHARTER Component structure draft. Open decisions: DEC-1216-b, -c, -d.

## Queue (last progress)
- [12-17 06:2x p62] 72/93 MB joint failure (now ties): per-budget KV:state exchange from cak1 (C directly) or a joint plan near the best single split; test vs JG72 / D93 at matched measured peak.
- [12-17 07:2x: blocked until a D1 method beats the incumbent on dev (p62 ties, p64 running); then redraw items] E-0137 revision (comparator = best G at <= equal memory, or the reproduced GGA+PW; redraw items).
- [12-17 07:2x: blocked on the same method choice; comparators settled: GGA+PW reproduced (p59), state ceiling 8 bit + PW (p60)] Method-contest prereg for D1 (PM-KVQ / KIVI / GGA+PW at matched measured memory, MATH + ZebraLogic, long-input guardrail).
- Closed (no adoption): lambda picks, DP static pick, front ladder, late switch, write-merge, compact GDN state, eviction, length-schedule joint, per-layer K/V mixing at fixed state, cause work DG82 > DW82, stride-1 costs (user stop), head-level JSD state DP (p51), state menu {2,3,4} (p54/p55).

## Recent
- 12-17 00-01h: cak1 derivation valid; p52-p56 state menu results; GGA code provenance.
- 12-16 p33-p51: corpus not score explains state gap; one-score joint wins at 82 MB only; head JSD collapses.
- 12-15 E-0136 p1-p3: per-head state DP beats GGA+PW rule at 7-9 MB (bf16 KV).

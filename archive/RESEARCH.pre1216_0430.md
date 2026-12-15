# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-16 00:3x KST (previous: archive/RESEARCH.pre1216_0030.md)

## Now
- Method in use: none adopted. Candidate for D1: **D = K3 KV (KIVI g128) + our per-head DP state allocation** (E-0118 per-head costs, GGA+PW codec with PW), sized to the memory budget. Adaptive KV:state re-splitting (progressive KV, length schedule, per-layer K/V mixing) does not beat D above ~75 MB.
- Why D (dev, unreviewed, MATH, paired over 120 items):
  - D − K3 + GGA+PW-rule state, same bytes: 82 MB +3.5±1.7 / +1.5±1.8 (two item sets, 4 seeds each); 93 MB +4.6±1.7 / +4.4±1.7. State 7 MB +16.2±2.5 (cliff); 12 MB (E-0136 plans) −1.0±1.7.
  - D93 (92 MB) 78.8% = KIVI K3/K4 + fp32 state 79.0% (121-137 MB); second set +0.4±2.3.
  - K4 = K3 at equal state (+2.7±1.9) but K3 + 20 MB state beats K4 + 7 MB state by 36.7±3.4 at equal memory: K3 is the KV floor that frees bytes for state; below ~9 MB state accuracy collapses; K2 KV −13 pt.
  - Joint per-layer K/V mixing − D: −0.4±1.6 (82), −3.3±1.9 (93); helps only at 72 MB where K3 cannot fit (+7.9±2.9 vs K2 + DP). CONFOUNDED: J93 cut state to 10.9 MB (D93 20 MB) to buy K4. p22 (same state plan, same KV bytes): mixed − uniform K3 = −1.0±1.6 (93), +1.0±1.6 (82): tie; the lever is state bytes, not KV layout.
  - Progressive KV to 2-bit (PM-KVQ style, our J) loses to fixed K3 + GGA state (−5.8±2.6 at 80 MB).
- p18 (00:5x): D beats PM-KVQ + GGA state by +6.2±2.4 (82 MB) / +11..12 (93 MB); PM-KVQ + fp32 floor 103 MB; ZebraLogic D − K3+GGA +3.4±2.3 / +4.6±3.2, D − KIVI K3 fp32 +1.1±2.7 (2 seeds).
- ZebraLogic 4 seeds (01:3x): D − G +3.5±1.7 / +2.6±1.9 (cell), D93 = KIVI K3 fp32. Caution: E-0136 A plans at 12/15 MB tie/lose to G (−1.0±1.7, −3.8±1.6): the win is plan-builder/budget dependent (p12 DK plans win at 9 and 20 MB).
- Engine: E-0126 p11 PASS — packed engine = vLLM accuracy (max 1.3 SE), but only 1.2-1.4x faster for 120-item runs (no refill).
- Study design (D-126): no eviction / no hard cap, trend curves vs mean peak memory; proxy chunked JSD vs original bf16 teacher; MATH p12 items (fresh120_p12) + p11 fresh120 as second set.
- CAUTION (03:1x, p23): at K3, G accuracy vs state bytes is non-monotone (72.3 / 77.1 / 76.2 / 74.2 at 9 / 12 / 15 / 20 MB) while D is ~flat (75.8 / 77.3 / 75.8 / 78.8); D − G at 12 / 15 MB = +0.2±1.5 / −0.4±1.9. D's wins sit on G's dips; vs the best G at <= equal memory D93 is ~+1.7 (noise). E-0137 (D93 vs G20) held: comparator to be revised before data.
- p25 (03:4x): unit JSD costs are resolved with a W16 student (SE 4-8x smaller, all positive), not with the W4 student (first-order random-sign response); harness deterministic. Unit costs for every joint DP = W16 student vs original bf16 teacher, same rule for KV and state.
- Running:
  - E-0128 p24b (exec): one-score unit costs (W16 student, bf16 teacher, 120 traces) -> joint DP J24 / DJ at 82, 93 MB -> accuracy vs D, G (gs15 0,1,2,4,5).
  - Reading process/readings/E-0128-k3chain (cx) on the K3 premise chain.
  - E-0128 p21 done: D − PM-KVQ+GGA state 4 seeds +6.0±1.7 (82) / +9.4±2.0 (93).
  - E-0137 (LOCKED 02:0x, Codex author, Sonnet reviews 1-2 + fix check): stage 1 = D93 vs K3 + GGA+PW-rule state (same bytes), 240 new MATH items x 4 seeds, one-sided 95% bound; scope = state-allocation contest at K3, 93 MB. revision 3 relocked (packed-arena memory gate); exec_4 ready; launch recheck 3 running; then launch on gs15 0,1,2,4,5,7.
- Next: after p18 -> method-contest prereg for D (fresh MATH + ZebraLogic, PM-KVQ / KIVI / GGA+PW at matched memory, long-input guardrail, D3 serving); state below 9 MB and <75 MB budgets as the joint-split regime.
- Armed wait: `python3 scripts/watch.py --until 04:25`.
- Open decisions: none (the 'adaptive split' claim narrows to low memory; report to user with the contest prereg).

## Standing
- Goal: CHARTER 1.1 D1 (G-31 b) — joint KV + recurrent-state allocation on Qwen3.5-4B W4 (awqclipstd), beat KIVI g128 / GGA+PW / PM-KVQ at equal measured memory on long output (MATH + ZebraLogic, cap 16K), no long-input loss. D2 paused (D-089). D3 packed engine >= 6,000 tok/s (met: S20 6,008 / K2S5 6,858 / JK128L16 6,471).
- Models: /SSD/huggingface only. PI accuracy runs: /SSD/actquant_rloop/E-0128/p12/p12acc.sh (jobs in p12/accjobs.txt, write via docker exec), outputs E-0132/acc12/pu_<TAG>.jsonl.

## Queue
- Method-contest prereg for D (after p18).
- Closed (no adoption): λ picks (E-0124), DP static pick, front ladder, late switch K3-LS20 (E-0132 p3), write-merge, compact GDN state (E-0134), eviction (E-0135), progressive/length-schedule joint J (E-0128 p9-p11), per-layer K/V joint plan (p12).

## Recent
- 12-15 E-0136 p1-p3: our per-head state allocation beats GGA+PW's own rule at 7-9 MB (bf16 KV), replicated on fresh items; 12 MB not confirmed.
- 12-15 user D-117..D-126: joint only, K/V separate, adaptive vs fixed split, chunked proxy, original teacher, no eviction, state-allocation contest.
- 12-14 E-0118 p1-p7: state plans beat PK at every cap 80-192 MB; long input no loss.

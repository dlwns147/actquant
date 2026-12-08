"""bench_selection_regret.py — how well does post_search's final pick actually
maximise BENCHMARK accuracy, and what would pick better?

Context
-------
post_search.py::select_joint (the --second_expr path that iter/post_search.sh
launches) picks the deployed architecture like this:

  1. recompute `memory` for every arch in the 2nd-stage archive,
  2. keep the archs inside the budget box [v(1-thr), v(1+thr)],
  3. rank by the archive's ALREADY-MEASURED loss (wikitext2 JSD,
     `wt2_jsd_pp128_s32` for the current SECOND_EXPR) and take the best -n,
  4. optionally (--bench_calib_dir) let a benchmark ranker re-order the
     measured-loss NEAR-TIES only (guard = max(0.001, 0.05*best)).

Step 3 is the whole selection. This script asks the only question that matters
for the final table: inside a fixed memory budget, does minimum wikitext2 JSD
find the arch with the best RULER / LongBench-E accuracy — and if not, what does?

Testbed
-------
The correlation campaign is the ONLY pool with both cheap proxies and real
benchmark labels on the same archs: 200 archs x 76 proxy metrics x (13 RULER
tasks @16384, LongBench-E). A post_search budget box is simulated as a sliding
window of `m` archs over memory-sorted order (a real +-0.5% box at 16384 holds
~41-970 archs of a 10-26k archive; the pool here has 200, so the window IS the
box, and m controls how tight it is).

Every learned rule is scored LEAVE-ONE-WINDOW-OUT: the proxy choice / model fit
never sees the window it is scored on. `oracle` and `worst` bracket the range.

Run:  python3 tests/bench_selection_regret.py [--m 10] [--dir <campaign>]

Findings (Llama-3.1-8B-Instruct 2607301912 + Qwen2.5-7B-Instruct 2608120441,
200 archs each, RULER@16384 13 tasks + LongBench-E; box = 10 near-iso-mem archs)
------------------------------------------------------------------------------
1. GLOBAL correlation is not the selection-relevant number. Over the whole pool
   `memory` alone gives tau +0.83 (RULER) / +0.89 (LBE), so every proxy inherits
   a big spurious tau from the capacity axis. post_search selects INSIDE a fixed
   budget, where that axis is constant. The current objective
   `wt2_jsd_pp128_s32` scores tau -0.83/-0.95 globally but only **-0.26 / -0.62
   IN-BOX** — i.e. it looks like an excellent proxy and is a poor selector.

2. Selection regret of the CURRENT rule (min archive loss in box), vs the best
   arch in the same box:
                        RULER          LongBench-E
     Llama   mean 6.18 pts (p90 18.8)   0.50 pts
     Qwen    mean 5.41 pts (p90 12.2)   0.73 pts
   In-box spread is 23.9 / 29.9 RULER pts, and RULER's own measurement noise is
   ~0.8 pts (split-half reliability 0.999), so this is a real, ~7x-noise loss.
   LongBench-E is nearly fine — wikitext2 JSD IS a decent LBE proxy.

3. A rank-average of the 5 proxies with the best IN-BOX tau (chosen leave-one-
   window-out, corpus-contaminated proxies excluded via
   correlation.py::contaminated_pairs) cuts RULER regret to 1.40 (Llama) /
   0.75 (Qwen) pts -- **-77% / -86%**, at zero benchmark cost.
   utils/bench_calib.py's genome ranker (PLS-8 one-hot), promoted from tie-break
   to full in-box ranker, reaches 1.89 / 1.24 — better than loss, worse than the
   proxy panel; genome+proxy is the best LongBench-E rule (0.16 on Llama).

4. PROTOCOL, NOT CORPUS, decides which benchmark a proxy predicts. Across
   wt2 / c4 / gov_report / qmsum / narrativeqa the in-box tau is set by the
   answer-phase protocol, not the text:
       prefill + answer window 512, decode stride 128  -> RULER  (tau -0.62..-0.72)
       prefill + answer window 128, decode stride 32   -> LBE    (tau -0.54..-0.74)
       full-sequence single teacher-forced pass        -> neither reliably
   Mechanism: the window must match the benchmark's GENERATION length. RULER
   answers are retrieval spans decoded over many steps against an evolving
   quantized KV cache; LongBench-E answers are short (measured: 2wikimqa 9.8
   words, hotpotqa 9.6, qasper 12.4). `wt2_jsd_pp128_s32` is a LongBench-shaped
   protocol being used to select for RULER.

5. WHERE THE BUDGET GOES IS THE BIGGEST LEVER. At FIXED memory,
       wbits      in-box tau vs RULER  -0.12 (Llama)  -0.49 (Qwen)
       eff_kvbits in-box tau vs RULER  +0.33 (Llama)  +0.71 (Qwen)
   Splitting each band at its median eff_kvbits, the KV-heavy half beats the
   W-heavy half by **+9.4 / +12.3 RULER pts** at identical memory -- while
   `wt2_jsd_pp128_s32` gets WORSE (+0.026 / +0.002) on those same archs. A
   2048-token wikitext2 objective barely exercises the KV cache, so minimising
   it pushes the budget toward weights, which is the wrong direction for
   long context. NOTE the optimum is INTERIOR: the eff_kvbits-argmax arch
   (= min wbits) is worse than the loss pick (39.9 vs 47.7 Llama), so this is
   "re-price the KV cache", not "spend everything on KV".

6. TRUE task headroom, against a measured FP16-weights + KV4 reference
   (save/ruler/2606011815_Llama... / 2606011823_Qwen...), NOT against 1.0:
       ruler_cwe FP ref is 0.26 (Llama) — our archs score 0.45-0.76, ABOVE it;
       ruler_qa_squad/hotpot FP ref 0.70/0.62 — also at or above.
     Those are task-difficulty floors with no quantization headroom. The real
     gap is concentrated in
       niah_multikey_3  +0.324 (Llama) / +0.300 (Qwen)
       niah_single_3    +0.190          / +0.128
       ruler_fwe/vt     +0.12
     which is exactly where tests/test_sink_ruler.py measured KV Hadamard
     rotation rescuing 2-bit KIVI (multikey_3 0.25 -> 0.55 sink16 -> 0.85
     sink16+rot). Rotation is implemented ONLY in tests/ — it is not wired into
     evaluator.py / model/ / search.py. (Qwen's reference cell
     niah_multivalue=0.00 is anomalous and excluded from its headroom total.)

7. Verifying k archs by actually benchmarking them reaches the box oracle:
   top3-by-proxy-panel leaves 0.30 (Llama) / 0.05 (Qwen) RULER pts of regret vs
   6.18 / 5.41 for k=1 by loss. top-k by LOSS is much weaker (2.89 / 2.38) —
   the shortlist has to come from a benchmark-aligned ranker or the good archs
   are never in it. CAVEAT: picking on the reported benchmark is test-set
   selection; verify on a disjoint RULER seed / LongBench subset and report on
   the full set.

14. WHY THE IN-BUDGET SPREAD IS HUGE AT SOME BUDGETS AND ~0 AT OTHERS.
    (visualize/selection_per_budget_picks.png — the wide rows are 4.86-5.63 GB.)
    RULER vs effective KV bits is a SIGMOID with a knee at eff_kvbits ~1.6-2.0.
    Measured over the 50 deployment archs:
        eff_kvbits 1.0-1.6  n=29  mean RULER 43.8  slope +132.4 pts/bit
        eff_kvbits 1.6-2.0  n= 9  mean RULER 78.8  slope  +30.3
        eff_kvbits 2.0-2.4  n= 6  mean RULER 89.6  slope   +1.6
        eff_kvbits 2.8-3.2  n= 3  mean RULER 91.0  slope   +2.3

      budget  RULER spread  eff_kv rng among the 5  mean eff_kv  local slope
      4.48G       4.21            0.058                1.15         62.3
      4.86G      13.69            0.042                1.21         51.6
      5.25G      17.17            0.222                1.59         48.8
      5.44G      20.77            0.435                1.52         39.8
      5.82G       5.98            0.651                2.16          7.6
      6.02G       1.32            0.290                2.26          3.4
      6.21G       2.66            0.790                3.19          2.9

    It is NOT that the candidates are more different at the wide budgets — the
    opposite: corr(spread, eff_kv RANGE among the 5) = -0.200. At 4.86 GB the
    five archs differ by 0.042 eff_kvbits and span 13.69 RULER pts; at 6.21 GB
    they differ by 0.790 (19x more) and span 2.66. What tracks the spread is
    SENSITIVITY: corr(spread, |local slope|) = +0.564.

    Regime: the wide budgets have 83-98% of K layers at 2 bits with mean K-prune
    42-59 of 128 channels — i.e. eff_kvbits 1.2-1.6, BELOW this repo's own
    documented floor (tests/test_kv_1bit_asym: "2-bit is the practical KIVI
    floor"). eff 1.2-1.6 is what 2-bit K plus half the channels pruned gives.
    The COMP_OBJ sweep's lower half pushes candidates past the cliff edge.

    Concretely at the widest budget (5.44 GB, spread 20.77):
      BEST  wbits 3.531  eff_kvbits 1.735  kvdim 84.2  K bits have 3s and 4s, prune mostly 32
      WORST wbits 3.600  eff_kvbits 1.300  kvdim 73.2  K bits nearly all 2, prune mostly 64
    Their wbits are within 0.07 of each other. The same memory went to KV in one
    and to weights in the other; 0.435 eff_kvbits on a ~40 pts/bit slope is
    ~17 points — the entire spread.

    => The variance is the W-vs-KV allocation choice (finding 12b) evaluated on
       the steep part of the KV curve. It is largest exactly where wikitext2 JSD
       is blindest, because a 2048-token objective cannot see a KV cliff that
       only exists at 16K context. Two levers: raise COMP_OBJ_MIN so candidates
       stay above the knee, or use a KV-aware ranker at the low budgets.

14b. CORRECTION (2026-09-13): THE SIGMOID ABOVE IS POOL-SPECIFIC AND ITS SLOPES
    ARE PARTLY AN ARTIFACT. Re-checked on the 200-arch correlation pool, WITHIN
    memory boxes (so eff_kvbits is not confounded with capacity):
        box mean eff_kv 1.0-1.6   3 boxes   slope  -1.9 pts/bit  spread  2.9
        box mean eff_kv 1.6-2.0  21 boxes   slope  +9.3          spread 24.1
        box mean eff_kv 2.0-2.4  13 boxes   slope  +4.8          spread 29.7
        box mean eff_kv 2.4-3.0   2 boxes   slope  +5.8          spread 16.2
        corr(box mean eff_kvbits, |local slope|) = -0.067   <- NO knee
    vs finding 14's 50-arch deployment pool (+132 / +30 / +1.6). Two reasons
    they disagree, both real:
      * different populations — the 50 archs are 10 budgets x top-5-by-loss from
        a real post_search archive; the 200 are quantile-sampled from per-axis
        PARETO FRONTS (expr_front=True, finding 19b).
      * the +132 pts/bit is fitted over a DEGENERATE x range. At 4.86 GB the
        five archs span 0.042 eff_kvbits and 13.69 RULER pts, so the "slope" is
        13.69/0.042 = 326 pts/bit — a ratio of a real spread to a near-zero
        denominator, not a measured sensitivity.
    WITHDRAWN: "RULER vs eff_kvbits is a sigmoid with a knee at 1.6-2.0", and
    with it the lever "raise COMP_OBJ_MIN above the knee" (there is no measured
    knee on the pool with clean capacity control).
    STILL STANDING, measured on BOTH pools:
      * corr(|local slope|, in-box spread) = +0.521 (200-arch) / +0.564 (50-arch)
        — where the model is more sensitive to the W/KV split, the in-box spread
        is larger. That is the mechanism; the sigmoid was a bad parameterisation
        of it.
      * the in-box spread itself: 23.9 RULER pts mean over 39 memory boxes.
      * the allocation story at 5.44 GB (best wbits 3.531/eff_kv 1.735 vs worst
        3.600/1.300, wbits within 0.07) — that is one concrete pair, unaffected.

15. THE KV-AWARE RANKER FINDING 14 ASKED FOR IS FREE: eff_kvbits, RE-RANKING A
    LOSS SHORTLIST. Same 50 deployment archs (10 budgets x top-5-by-loss), now
    reading the 11 correlation.py proxies that were measured on them.

      ranking signal inside the box of 5      regret  best  cost/arch
        mini-RULER n=5                          0.42   7/10   2.5 min
        eff_kvbits                              1.12   8/10   0  (analytic)
        eff_kbits                               1.34   6/10   0
        c4_ppl_pp512_s128   (best proxy)        1.87   6/10   ~1 min
        wt2_ppl_pp512_s128                      2.04   5/10   ~1 min
        ... 9 more proxies                 2.63-4.63  2-6/10   ~1 min
        arch0 as deployed (bench-calib)         3.36   2/10
        wt2_jsd_pp128_s32   (CURRENT)           5.59   2/10   ~1 min

    A number already computed by get_net_info in select_joint beats every
    GPU-measured proxy. It picks the exact best at 8 of 10 budgets, missing only
    5.05 GB (6.42) and 5.63 GB (4.79).

    WHERE THE PROXIES LOSE IS EXACTLY THE WIDE BOXES.  Split the 10 budgets into
    the 3 widest-spread (4.86/5.25/5.44) and the 3 narrowest (5.82/6.02/6.21):
        signal                     steep3   flat3
        eff_kvbits                   0.00    0.00
        mini-RULER n=5               0.00    0.14
        c4_ppl_pp512_s128            2.35    0.15
        gov_jsd_pp128_s32            5.61    0.21
        gov_jsd_pp512_s32_chat       9.71    0.01
        qmsum_ppl_pp128_s32          9.99    0.14
    corr(per-budget regret, in-box spread) is +0.57..+0.92 for the gov/qmsum
    family: EVERY proxy is fine where nothing is at stake and wrong where the
    20-point spread lives. Reporting one mean regret hides this.

    WHY eff_kvbits WINS HERE AND FAILS AS AN OBJECTIVE (reconciles finding 5).
    In-box rho(eff_kvbits, RULER) = +0.650 averaged over the 10 budgets, and
    +1.00 at the widest (5.44 GB). Per-box linear R2 on the in-box RULER
    differences: eff_kvbits 0.548, wt2_ppl_pp512_s128 0.420, gov_jsd_pp128_s32
    0.378 (mini-RULER 0.776). But argmax eff_kvbits over a WHOLE box is a
    disaster — the optimum is interior (finding 5). Validated on the 200-arch
    pools, box = 10 / 30 near-iso-mem archs, target RULER:
        rule                              Llama-10  Llama-30  Qwen-10  Qwen-30
        loss (CURRENT)                       6.18      7.25     5.41     6.13
        argmax eff_kvbits over whole box    10.26     17.63     3.30     8.18
        loss-top3  -> argmax eff_kvbits      3.14      4.16     2.68     2.80
        loss-top5  -> argmax eff_kvbits      2.82      4.73     1.93     2.08
        loss-top8  -> argmax eff_kvbits      2.37      3.77     1.27     1.68
    i.e. -50 to -78% regret vs loss on all four cells, as long as the shortlist
    is a SMALL fraction of the box. At K = box size it degenerates to the bad
    standalone rule (Llama-10 K=12 -> 10.26). Loss is the sanity filter that
    keeps eff_kvbits from running off the interior optimum; eff_kvbits breaks
    the near-ties loss cannot see. eff_kbits is interchangeable (K side carries
    it, as finding 14's K-bit/K-prune contrast predicts).

    RULER ONLY — it HURTS LongBench-E: loss 0.50 -> 0.91 (top3) / 2.20 (top5)
    on Llama-10; Qwen-10 0.73 -> 0.60 / 0.81. Consistent with finding 4:
    wikitext2 JSD is already a good short-answer proxy, and LBE does not sit on
    the KV cliff.

    ADDING eff_kvbits TO A PROXY HELPS EVERY PROXY EXCEPT mini-RULER
    (rank-average of the two, on the 50 deployment archs):
        qmsum_ppl_pp128_s32        4.58 -> 1.16    gov_jsd_pp512_s32_chat 4.63 -> 1.29
        gov_jsd_kt_pp512_s128_q7b  3.98 -> 1.34    gov_ppl_pp128_s32      3.40 -> 1.29
        c4_ppl_pp512_s128          1.87 -> 1.12    mini-RULER n=5         0.42 -> 0.83
    Every proxy converges to ~1.1-1.3, i.e. to eff_kvbits' own number: the free
    signal is doing the work. mini-RULER is the only signal that already knows
    what eff_kvbits knows, and diluting it costs 0.41.

    AND NO, THE PROXIES ARE NOT BLIND TO KV. In-box rho(proxy, eff_kvbits) is
    +0.35..+0.78 for all 11 — gov_jsd_kt_pp512_s128_q7b tracks it hardest
    (+0.78) and has the 2nd-worst regret (3.98); mini-RULER tracks it least
    (+0.40) and has the best (0.42). Sensitivity to the KV axis is not the
    thing to maximise (finding 10's caveat, now on the deployment archs).

    CAVEAT: 10 boxes is a small sample and eff_kvbits was not chosen blind (it
    is finding 5's hypothesis). The 200-arch table above is the out-of-sample
    check: 4/4 cells for RULER, 3/4 against for LBE. The best 2-/3-way free
    combo found by search (eff_kvbits+kvbits+kdim, 0.79) is NOT reported as a
    result — 120 combos over 10 boxes is overfitting.

17. THE 9 NEW METRICS FINDING 16 PROPOSED — MEASURED ON GPUs, 200 archs each
    (2026-09-09/10, 200/200 jobs COMPLETED, 26.9 min/arch, ~90 GPU-hours).
    Finding 16 made three prospective predictions about metrics that did not
    exist yet. The registry now has them (utils/metric_specs.py: 4 new GROUPS,
    9 new METRIC_TASKS), so the predictions are settled rather than argued.

    VERDICT: 2 of 3 confirmed, the headline one REFUTED, and the net practical
    answer to "do we need new proxy metrics?" is NO — the registry already
    held the best one. What the sweep bought is a closed question and a
    prospectively-validated model, not a better selector.

    (a) REFUTED — the calibration-seqlen knob is SATURATED at 8192. Finding 16
    predicted 16384 would rotate past 44 deg onto RULER's +50. It rotates 0-1:
        window pp128_s32, gov_report:  sl2048 36-37 deg  regret 3.88-4.11
                                       sl4096 38          2.89-3.56
                                       sl8192 42-44       2.15-2.23
                                       sl16384 44         1.90   <- NEW
        window pp512_s128, gov_report: sl8192  56         1.16
                                       sl16384 56         1.10   <- NEW
    Doubling the calibration length doubles the forward cost and moves the
    angle by 0-1 deg. Head-to-head vs the incumbent best (gov_ppl_pp512_s128,
    0.95), paired bootstrap over the 39 boxes:
        nqa_ppl_sl16384_pp512_s128  0.82  delta -0.13  95% CI [-0.39,+0.10] p=0.31
        gov_ppl_sl16384_pp512_s128  0.90  delta -0.05  95% CI [-0.15,+0.00] p=0.73
        gov_jsd_pp512_s128_sl16384  1.10  delta +0.16  95% CI [+0.00,+0.43] p=0.26
    NOT significant. The leave-one-box-out CV does switch to the new metrics
    (39/39 boxes) and its regret goes 1.41 -> 1.00 at box 10, but that delta is
    also not significant (95% CI [-1.34,+0.12]) and REVERSES at box 30
    (2.02 -> 2.14). => Do not pay 2x for the 16384 tier.

    (b) CONFIRMED, and it is a WARNING not an opportunity — decode depth past
    512 keeps rotating and therefore OVERSHOOTS +50 deg. Same group, same
    documents, only the answer window changes:
        gov_ppl @sl8192   pp128_s32   43 deg  regret 2.51
                          pp512_s128  54       0.95     <- optimum
                          pp1024_s256 59       2.10   p=0.027 vs optimum
                          pp2048_s512 61       3.05   p=0.001
                          full seq    62       4.13   p<0.001
        gov_ppl @sl16384  pp512_s128  54       0.90
                          pp1024_s256 58       2.09
                          full seq    62       4.04
    Monotone in BOTH angle and regret, at two lengths, significant. 512 is an
    OPTIMUM, not a floor: it wins because it lands nearest the target angle,
    not because it is the longest. This is the first PROSPECTIVE test of
    finding 10's "match the target's sensitivity, don't maximise it" — the
    metrics were built to overshoot and they did, in the predicted direction.

    (c) THE WINDOW DOMINATES, LENGTH IS SECOND ORDER. Refines finding 16, which
    credited both knobs equally. Measured leverage:
        answer window 128 -> 512  : +11 deg  (43 -> 54, one group, one corpus)
        seqlen 2048 -> 8192       : +6 deg   (37 -> 43, window held at 128)
        seqlen 8192 -> 16384      : +0-1 deg (saturated)
        corpus (gov/wt2/c4/nqa/qmsum at a matched protocol): ~2 deg
        n_sample (4 / 8 / 128)    : 0 deg (noise only)
    Mechanism: the prefill length sets how much quantized KV exists, the window
    sets how many decode steps read it. Length saturates once the cache is
    already long relative to the answer; the window never does.

    (d) THE ANGLE MODEL SURVIVED A PROSPECTIVE TEST — corr(|angle - target|,
    regret) = +0.948 over 105 signals (RULER) and +0.903 (LongBench-E). The 9
    new metrics were placed on the ladder BEFORE measurement and every one
    landed where the model put it. The strongest evidence is the DOUBLE
    DISSOCIATION: LongBench-E's own in-box direction is +35 deg, not +50, and
    the entire ranking flips accordingly —
        signal                      angle  RULER regret   LBE regret
        wt2_jsd_pp128_s32             27      6.18  (worst)  0.50  (BEST)
        gov_jsd_pp128_s32_sl16384     44      1.90           0.71
        gov_ppl_sl16384_pp512_s128    54      0.90           1.85  p<0.001 worse
        nqa_ppl_sl16384               63      4.70           4.78
    Same 105 signals, same archs, one number (the target's angle) flips which
    end of the ladder wins. `--angles` in this script reproduces both tables.

    COST LEDGER, so this is not re-run by accident: 200 archs x 26.9 min =
    ~90 GPU-hours for 9 metrics, of which AWQ quantization is 9:49/arch (37%) —
    which is why all 9 went in ONE sweep. Per-metric: the two 16384 JSD tasks
    are 14 s each and SHARE one 35.5 s FP-teacher pass (B_pp_sl16384 +
    B_lt128_sl16384), so the window control was nearly free; each 16384 PPL task
    is 101-112 s (64 docs x 16384 = 1.05M scored tokens, the same budget as the
    8192 tier's 128 x 8192).

    WHAT TO ACTUALLY DO (unchanged by this sweep, which is the point):
    keep `gov_ppl_pp512_s128` — seqlen 8192, answer window 512, stride 128,
    n_sample 128, no FP-teacher pass. It was already in the registry.

18. THE SEARCH PHASE CANNOT AFFORD n_sample — AND DOES NOT NEED TO.
    Findings 15-17 all scored the POST-SEARCH task (rank ~10 archs in one budget
    box, one measurement each). The SEARCH objective is a different economy:
    second_search measures 11,000 archs per run (measured: iter_19.stats archive
    = 11000 rows, 4 runs), so a metric's cost is multiplied by 11,000 while the
    FP-teacher pass is paid ONCE (dense_logits are arch-independent —
    evaluator.py:176/292 take `precomputed_dense_logits`).

    COST MODEL, measured on the canary (A100-80GB, ~9.3k forward tok/s):
        gov_jsd_pp128_s32_sl16384    8 x 16384 = 131k tok   14.2 s
        gov_jsd_pp512_s128_sl16384   8 x 16384 = 131k tok   14.5 s
        gov_ppl_pp1024_s256        128 x  8192 =1049k tok  109.9 s
        gov_ppl_sl16384_pp512_s128  64 x 16384 =1049k tok  111.1 s
    => cost = n_sample x seqlen, to within 4%. And THE ANSWER WINDOW IS FREE:
    14.2 vs 14.5 s for the same group at last_tokens 128 vs 512. `last_tokens`
    and `stride` do not change the token count — the prefill dominates — so the
    knob that carries ALL the angle (+11 deg, finding 17c) costs NOTHING.

        metric                     tok/arch  s/arch   11k archs   angle  regret
        wt2_jsd_pp128_s32 (27 deg)     262k    27.4    86 GPU-h     27     6.18
        wt2_jsd_pp512_s128             262k    27.4    86 GPU-h     56     1.50
        gov_jsd_pp512_s128              66k     6.9    21 GPU-h     56     1.16
        gov_jsd_pp128_s32               66k     6.9    21 GPU-h     43     2.23
        gov_ppl_pp512_s128 (17's best)1049k   109.8   344 GPU-h     54     0.95
    The post-search winner is a PPL name: `--loss_only` (second_search.sh:131,
    metric_specs.py:1446 require metric=loss) REFUSES it, and 344 GPU-h per axis
    settles it anyway. The search phase needs a JSD name, and the best JSD name
    is not the expensive one.

    THE A/B IS ALREADY RUN — BOTH ARMS EXIST ON DISK. second_search_new emits
    matched pairs launched minutes apart on identical configs:
        2609041757 Llama _st32_pp128     stride 32,  last_tokens 128   (27 deg)
        2609041807 Llama _st128_pp512    stride 128, last_tokens 512   (56 deg)
        2609041812 Qwen  _st32_pp128
        2609041906 Qwen  _st128_pp512
    11000 archs each, same n_sample=128 / seqlen=2048, i.e. IDENTICAL COST.
    Both repo defaults (scripts/search.sh:315/335, second_search.sh:110/112) are
    already stride=128 / last_tokens=512 — the pp128_s32 arm is the deviation,
    and it is the arm whose loss `select_joint` has been ranking on (finding 2's
    6.18-pt regret). Point --second_expr at the _st128_pp512 archive: zero
    GPU cost, in-box regret 6.18 -> 1.50.

    CHEAPER STILL: `gov_jsd_pp512_s128` is n_sample=8 x seqlen 8192 = 66k tok,
    4x CHEAPER than today's objective (21 vs 86 GPU-h per 11k-arch run) and
    better (1.16 vs 6.18). CAVEAT, stated rather than hidden: n_sample=8 is 8
    documents. Its measured in-box noise is no worse than the n=128 metric
    (structural R2 0.481 vs wt2_jsd_pp512_s128's 0.447) and document variance
    cancels in arch-vs-arch comparisons (they are paired on the same docs), but
    "ranks 10 archs in a box well" is NOT the same claim as "trains a good
    surrogate over 11,000 archs" — the DOE/surrogate side of that is untested
    here. Prefer it for the axis searches; A/B it against _st128_pp512 before
    trusting it for the joint stage.

    UNTESTED MIDDLE OPTION worth one run: a `gov_jsd_pp512_s128_n32_sl8192`
    group (32 x 8192 = 262k tok = EXACTLY today's cost, dense_logits 32 x 512 x
    vocab = 4.2 GB, CPU-parked via dense_logits_device). Long context + right
    window + 4x the documents of B_pp. The reason B_pp stops at n=8 is the 16.8
    GB teacher set at n=128, and n=32 is the largest that stays comfortable.

19c. LOCAL OR GLOBAL? LOCAL — AND 19b's OWN CONTROL WAS THE CONTAMINATED ONE.
    Ranking every window scheme by how well it controls capacity settles both
    questions at once (R2 = fraction of in-box RULER variance explained by
    memory alone; lower = better controlled):

      regime                      sd(mem)  R2(R~mem)  corr(W,KV)  spread
      memory box  (post-search)    0.028GB    0.176      -0.913     23.9   <- BEST
      KV-axis (wbits fixed)        0.091      0.792      -0.014     32.1
      both fixed (NN in W,KV)      0.084      0.799      +0.008     22.1
      GLOBAL (all 200 archs)       0.486      0.812      +0.112     92.9
      W-axis (eff_kvbits fixed)    0.420      0.860      -0.028     76.0   <- WORST

    (a) GLOBAL IS NEARLY VACUOUS: 81% of global RULER variance is memory alone.
    A metric that scores well globally has mostly demonstrated that it knows
    "more bits is better" — that is finding 1's tau +0.83/+0.89 confound, and it
    is why global tau ranks wt2_jsd_pp128_s32 as excellent (-0.83) while its
    in-box tau is -0.26. Use global as a FILTER (any metric with |tau_global| >
    ~0.8 passes; nearly all 29 do), never as the ranking.

    (b) THE MEMORY BOX IS THE ONLY CAPACITY-CONTROLLED REGIME (0.176) AND IT IS
    ALSO LITERALLY THE DECISION: post_search.select_joint picks inside
    [v(1-thr), v(1+thr)], so the deployment budget FIXES memory. Its -0.913
    W/KV collinearity is not a nuisance to be engineered away — it IS the
    decision (trade weights against KV at a fixed budget). Finding 16b was right
    that the collinearity makes the ANGLE ill-conditioned; it does not make the
    REGRET ill-conditioned, and regret is what we report.

    (c) I HAD THE HIERARCHY BACKWARDS IN 19b. The per-axis windows I built to
    "fix" the collinearity re-introduced the capacity confound (0.79-0.86, i.e.
    WORSE than global for the W axis), and the nearest-neighbour "capacity-
    controlled" regime of 19b is 0.799 — MORE contaminated than the memory box,
    not less. So 19b's ranking flip (pp128_s32 over pp512_s128) came from the
    dirtier regime and does NOT overturn the memory-box result. Withdrawn:
    19b(b)'s claim that the window choice is unresolved.
    STILL STANDING from 19b: expr_front=True + quantile sampling really do make
    this a thin near-optimal shell, and the W-axis column of finding 20 really
    is saturated (all 29 metrics within 0.65 pts on a 76-pt spread) — but the
    reason is now clear: the W-axis scheme is the WORST-controlled of the five,
    so it measures capacity tracking and nothing else.

    (d) THE STRUCTURAL REASON NO SCHEME ESCAPES BOTH PROBLEMS: memory ~
    f(wbits) + g(eff_kvbits). Fixing memory FORCES the W/KV anticorrelation;
    decorrelating W and KV FORCES memory to vary. The two failure modes are
    complementary, so "control both" is not available on any pool with this
    structure — you choose which confound to accept, and for a deployment
    decision under a memory budget the right choice is to fix memory.

    => ANSWER: rank metrics in the MEMORY BOX (local). That restores findings
       2/16/17/20-post-search as the load-bearing ones:
         wt2_jsd_pp128_s32 (incumbent)  6.18
         wt2_jsd_pp512_s128             1.50
         gov_jsd_pp512_s128             1.16
         gov_ppl_pp512_s128             0.95  (PPL — post-search only)
       and pp512_s128 IS the right window, from the best-controlled regime.

19b. CORRECTION TO FINDINGS 19-20: EVERY REGIME IN THIS POOL IS A CAPACITY
    TEST, so the W-axis result is nearly vacuous and the per-axis metric RANKING
    is not stable. Measured 2026-09-11, prompted by "are the 200 archs globally
    selected?" — yes, in two ways that matter:
      * sample_meta.json has expr_front=True — the pool is drawn ONLY from each
        per-axis archive's PARETO FRONT. Every arch is already a good allocation
        at its own budget; there are no bad-allocation archs to discriminate
        against.
      * it is quantile-sampled over (metric_w, metric_eff_kv), i.e. DESIGNED to
        span both axes — which is why memory varies so widely inside any slice
        of one axis.

    Consequence, measured: capacity explains most of the in-box RULER variance
    in EVERY window scheme I can build on this pool.
        regime                       spread  sd(mem)  R2(RULER~axis)  R2(RULER~memory)
        W-axis  (sort by eff_kvbits)  76.0   0.420GB      0.859            0.860
        KV-axis (sort by wbits)       32.1   0.091GB      0.831            0.792
        both fixed (NN in W,KV)       22.1   0.084GB      0.775 (W)        0.799
    Even holding BOTH axes fixed, memory still explains 0.799. There is no
    capacity-free regime here.

    (a) THE W COLUMN OF FINDING 20 IS SATURATED, NOT INFORMATIVE. All 29 metrics
    score 0.00-0.65 on a 76-pt spread with mean |tau| 0.896 (min 0.730) — the
    test cannot separate them because every text metric tracks weight CAPACITY
    equally well. DO NOT read finding 19a as "the W-axis metric does not
    matter"; read it as "this pool cannot tell". The genuine W-axis question —
    which per-LAYER allocation is best at the same average wbits — is not
    answered by these windows. The cost argument for a cheap W metric survives
    (nothing is lost that we can measure), the quality claim does not.

    (b) THE KV COLUMN IS REAL BUT THE RANKING IS REGIME-DEPENDENT. Re-scored in
    the capacity-controlled regime (167 nearest-neighbour windows in (wbits,
    eff_kvbits), spread 22.1 pts, random pick 11.12) the order CHANGES:
        metric                        KV-axis   capacity-controlled
        gov_jsd_pp128_s32_n128_sl8192   1.06        0.78  (1st)
        gov_jsd_pp128_s32_sl16384       0.92        0.89  (2nd)
        gov_jsd_pp512_s32               1.20        0.92  (3rd)
        gov_jsd_pp32_s8                 0.43 (1st)  1.04  (5th)
        gov_jsd_pp512_s128              0.70 (3rd)  1.44 (17th)
        wt2_jsd_pp512_s128              0.88 (8th)  1.34 (14th)
        wt2_jsd_pp128_s32 (INCUMBENT)   2.82(28th)  1.77 (21st)
        wt2_jsd (full-seq)              1.34        3.18 (last)
    i.e. pp512_s128 wins where capacity dominates, pp128_s32 wins where it is
    controlled. Finding 20's "6 metrics tied on both axes" was computed in the
    capacity-dominated regimes and does NOT survive this control.

    WHAT IS STABLE ACROSS ALL THREE REGIMES (this is the defensible part):
      * the incumbent wt2_jsd_pp128_s32 is never good at anything KV-related:
        2.82 (KV-axis, 28/29), 1.77 (capacity-controlled, 21/29), 6.18 (mem-box)
      * long-context gov_report metrics beat wikitext2@2048 metrics everywhere
      * full-sequence, no-answer-window metrics (wt2_jsd, wt2_jsd_lt128,
        gov_jsd, *_s512) are always near the bottom
    WHAT IS NOT STABLE: the window choice (pp128_s32 vs pp512_s128) and
    therefore every specific metric recommendation in findings 19-20.
    => Defensible advice: "use a long-context gov_report answer-phase JSD".
       NOT defensible from this pool: which answer window.
    To settle the window, a pool is needed that is NOT expr_front-filtered and
    holds memory genuinely fixed — e.g. the 20x20 grid pool
    (2607101617_..._n400_s0_grid20x20s), which has 400 paired-factorial archs
    but NO RULER labels; labelling it is the missing experiment.

19. SHOULD THE W-AXIS AND KV-AXIS SEARCHES USE DIFFERENT METRICS? YES for KV,
    NO (except on price) for W. The per-axis searches face a DIFFERENT ranking
    problem from post-search selection, and unlike the memory box they are
    WELL-CONDITIONED. Regimes built on the 200-arch Llama pool as sliding
    windows of 10 over the axis that is held fixed:

      regime                       corr(W,KV)  sd wbits  sd eff_kv  RULER spread
      KV-FIXED  (= W-axis search)     -0.028     0.482     0.041      76.0 pts
      W-FIXED   (= KV-axis search)    -0.014     0.029     0.640      32.1
      MEM-box   (= post-search)       -0.913     0.098     0.615      23.9
    The per-axis windows break the collinearity that makes finding 16b's angle
    ill-conditioned (-0.913 -> ~0), so these are the trustworthy regimes.

    Leave-one-window-out CV over the 29 SEARCH-LEGAL proxies (task metric=loss,
    no key-token, no custom loader — the `--loss_only` predicate), vs the
    incumbent `wt2_jsd_pp128_s32`, paired bootstrap over the 39 windows:

      regime          incumbent  CV best   delta   95% CI          CV's pick
      W-axis             0.02      0.02    +0.00  [+0.00,+0.00] ns  wt2_jsd_pp128_s32 39/39
      KV-axis            2.82      1.15    -1.66  [-3.39,-0.09] *   wt2_jsd_s512 35/39
      post-search        6.18      1.50    -4.68  [-6.96,-2.59] *   gov_jsd_pp128_s32_chat 34/39

    (a) THE W AXIS DOES NOT CARE. 76 points of RULER spread and EVERY metric
    lands at 0.00-0.03 regret (in-box tau -0.90 to -0.94 across the board); the
    CV cannot separate them and its "win" is +0.00 with a zero-width CI. Weight
    damage shows up in every text metric — there is nothing subtle to detect.
    => Change the W-axis metric only to SAVE MONEY, and the saving is large:
        gov_jsd_pp128_s32_n4_sl2048   4 x 2048 =  8k tok   0.9 s/arch  regret 0.01
        gov_jsd_pp128_s32_n8_sl2048   8 x 2048 = 16k tok   1.7 s/arch  regret 0.00
        wt2_jsd_pp128_s32 (CURRENT) 128 x 2048 = 262k tok 27.4 s/arch  regret 0.02
       30x cheaper for +0.01 pt on a 76-pt spread. On an 11,000-arch axis run:
       86 GPU-h -> 2.8 GPU-h.

    (b) THE KV AXIS DOES CARE — 1.66 pts, significant. This is where a metric
    choice buys accuracy in the search phase. It is also where the cheap W-axis
    winners are actively bad, which is the cleanest proof that one metric cannot
    serve both axes:
        signal                        W-axis   KV-axis
        gsm8k_jsd_pp_s128               0.00     13.70   <- perfect / catastrophic
        gov_jsd_pp128_s32_n4_sl2048     0.01      2.23
        wt2_jsd_pp128_s32 (CURRENT)     0.02      2.82
        gov_jsd_pp512_s128              0.11      0.70
        gov_jsd_pp512_s128_sl16384      0.11      0.68
    A metric can be top-of-table on one axis and 13.7 pts wrong on the other.

    (c) THE THREE REGIMES PICK THREE DIFFERENT METRICS, and none of them is the
    metric finding 17 crowned for post-search (`gov_ppl_pp512_s128`, which is a
    PPL name and refused by --loss_only anyway). So "one objective for
    everything" is the wrong shape; per-stage metrics are measurably right.

    HONESTY ON THE PICKS: the "does it matter" answer (a/b) is solid — it rests
    on 39 windows x 29 metrics with bootstrap CIs. The "which exact metric"
    answer is NOT robust: the CV's KV-axis choice `wt2_jsd_s512` (full-sequence,
    stride 512, no answer window) is a surprise I have no mechanism for, and the
    best-of-29 winner in-sample was `gov_jsd_pp32_s8` (0.43) which the CV does
    NOT pick — i.e. that 0.43 was hindsight bias, caught only by running the CV.
    Treat the specific names as candidates to A/B, not as settled.
    RECOMMENDED A/B: W axis -> gov_jsd_pp128_s32_n8_sl2048 (30x cheaper);
    KV axis -> gov_jsd_pp512_s128 or its _sl16384 twin (0.70/0.68, 4x cheaper
    than the incumbent AND -2.1 pts better) rather than the CV's wt2_jsd_s512,
    because those two are consistent with findings 4/17 while wt2_jsd_s512 is
    not consistent with anything measured so far.

34. "n_sample" IS NOT THE SAMPLE COUNT, AND WHERE THE REMAINING REGRET LIVES.
    (2026-09-15)

    (a) LOADER FACT (from the eval logs, batch_size=1). The wikitext2 / c4 LOSS side
    (get_*_trainenc) joins n_sample shuffled dataset ROWS and cuts that stream into
    seqlen windows: wikitext2 rows are lines, so every wt2_jsd_* / wt2_*_chat "n128"
    metric is 4 windows x 2048 of stitched unrelated paragraphs ("A_pp_chat/
    chat:wikitext2: dense_logits ready (4 batches)"); c4 is 32-33 windows. The PPL
    side (get_wikitext2 / get_c4) IGNORES n_sample and scores the whole split:
    wt2_ppl* = 141 contiguous windows, c4_ppl* = 252. gov_report is per document
    (n8 = 8, n128 = 128). Consequences:
      - every wt2 JSD-vs-PPL pair compares 4 stitched windows with 141 coherent ones
        (~35x the scored tokens), not a loss function with another;
      - 32(a)'s "wt2 ~190k tok/s" and "PPL path ~16x slower" are sample-count
        artefacts: wt2_jsd is 1.4 s because it is 4 windows, and gov_ppl (n128) vs
        gov_jsd (n8) is exactly the 16x document ratio;
      - the factor table's n and corpus effects for wt2 carry this relabelling.

    (b) PPL vs JSD, paired (band / front, bootstrap 95% CI):
        Llama gov pp512_s128  PPL n128 vs JSD n8     -0.21 [-0.70,+0.04] / -0.22 [-1.06,+0.21]
        Llama gov pp128_s32   same docs, both n128   +0.36 / +0.99  (PPL worse)
        Llama JSD n8 -> n128  (pp128_s32)            -0.08 / -0.17  (flat)
        Llama wt2 pp512_s128  141 vs 4 windows       -0.46 [-0.93,+0.02] / -0.97
        Qwen  gov pp512_s128                         -0.04 / -0.09
        Qwen  gov pp128_s32   same docs, both n128   +0.30 / -0.28
    PPL's edge appears only where it has many more / more coherent tokens, is inside
    the CI everywhere, and more JSD documents do not reproduce it on Llama. The
    queued CE-vs-JSD factorial (identical windows) is the clean test.

    (c) METRIC NOISE IS NOT THE BOTTLENECK. Good metrics already agree in-box
    (tau 0.76 Llama / 0.90 Qwen between the recommended gov metric and
    wt2_jsd_pp512_s128_chat). Rank-averaging two metrics, held out over 60
    memory-stratified half-pool splits: fixed pair minus recommended single
    -0.01 +- 0.06 (Llama), -0.05 +- 0.04 (Qwen); choosing the best pair on half A
    is no better than choosing the best single. So averaging metrics or adding
    samples of the same kind buys ~nothing; the residual is a misranking every
    JSD-style metric shares, plus label noise.

    (d) [CORRECTED by 35] Llama RULER@16K vs @32K labels on the same archs: in-box
    tau 0.806 (global 0.956); scoring the 14 chat candidates against the 16K+32K
    mean keeps their order (Spearman 0.96) and drops gov_jsd_pp128_s32_chat from
    1.19 to 0.81. This was first read as label noise, but in-box label reliability
    is 0.98 (35), so 16K and 32K are mostly DIFFERENT TARGETS, not noisy copies;
    the drop says the metric tracks 32K a little better, nothing about noise.

46. MARGIN DEPLOYMENT PREFLIGHT + OPT-IN MEASURED HYBRID (2026-09-18).

    Both recommendation JSONs were rewritten with --recommend --chat_only and
    --resolve --model_name verified. Full 200-arch pool, 39 bands / 17 budgets:
      Llama gov_margin_pp128_s32_chat   band 0.910 / front 1.077 / tau 0.691 / 7.4 s
      Qwen  gov_margin_pp512_s128_chat  band 0.668 / front 0.501 / tau 0.765 / 6.4 s
    The recommender's 6.7 s/arch in both rows is a SCALED ESTIMATE, not a margin
    timing. Direct model-specific timings are saved in
    save/metric_recommend/margin_measured_costs_260918.json (forward only;
    exclude teacher setup and weight quantization). Use those with the regrets.

    Preflight caught three deployment issues before fan-out:
      * per-axis search.sh emitted an empty --max_value for margin;
      * NSGA3 and MCKP inherited a 0.7 JSD cap, while measured margin ranges are
        Llama 0.298..2.722 and Qwen 0.289..3.074. The wrappers now pass 50 for
        margin, preserving valid rankings rather than flattening them at 0.7;
      * PSI/joint need matching per-axis margin archives, which do not yet exist.
        Discovery now requires a completed results.txt, not a partial snapshot.
    Canary 962383 was cancelled while PENDING (old wrapper). Corrected Llama
    wbits 962387 reached architecture evaluation with margin/max_value=50 before
    fan-out: eff_kvbits 962457, NSGA3 962458, MCKP 962459. Dependency job 962462
    runs the existing PSI/joint launchers only after BOTH per-axis jobs succeed;
    their archive-completion checks also reject a wrapper-masked Python failure.
    These are LIVE SEARCHES, not new end-to-end RULER results. Post-search and
    Qwen follow completed Llama validation. Qwen's 16K budget grid still needs
    setting (QWEN_BUDGET_MIN/MAX); old launcher zeros now fail before submission.

    post_search --rerank_metric B --rerank_topk K measures B on the UNIQUE top-K
    by archive loss inside EACH budget, then benchmarks only the best -n by B.
    Default OFF; incompatible with the benchmark-trained tie-break. Teacher
    logits/evaluator are shared with final evaluation. rerank.json records A/B,
    archive indices, metric hash, finite failures, winners, setup and per-arch
    time INCLUDING weight builds. Twelve CPU contract tests cover selection,
    teacher sharing and the benchmark boundary; GPU validation remains pending.
    Post-search artifact directories include source/rerank identifiers so four
    arms starting in the same minute cannot overwrite one another.

    MCKP's default front_eval=predict actually stores additive predictions.
    Earlier descriptions calling its 63,511 rows "measured" were wrong. The
    post-search launcher now requires measured re-ranking for that mode; this
    changes the MCKP decision rule, so separate that ablation from a pure metric
    comparison. The other three archives already contain measured losses.
    Also the earlier 4-way RULER runs used HQQ SEARCH -> AWQ DEPLOYMENT, confirmed
    from saved meta.json. Preserve that transfer for the requested comparison;
    switching the final evaluator to HQQ would confound the metric effect.
    Completion gates use scontrol (sacct is root-only on this cluster).

260. THE STAGE-2 PREDICTOR: A GP ON THE GENOME WITH A BLOCK-FACTORISED SE KERNEL (stage2_pal.py I; 2026-10-15; user: "pick the
    predicted new Pareto candidates from the product with the predictor", "if cubic optimisation does not reduce the cost, just use
    the GP"). Held-out products (as 259 G), resid sd / low-wbits third / in-box tau 16K, 128K:
                                   Llama n=4k                    Qwen n=4k
      cubic RBF (stage 1's)        .0197 / .0201 / .869, .898    .0174 / .0213 / .908, .907
      SE GP, 3 block lengthscales  .0179 / .0174 / .882, .902    .0171 / .0217 / .914, .910   (n=8k: .0162 / .0147)
      SE GP, 13 module lengthscales .0176 / .0171 / .884, .903   .0166 / .0209 / .917, .912   (2.3x slower to fit)
      ARD Matern-3/2, 415 genes    .042 (Llama) / .078 (Qwen), over-confident -> rejected
    The SE kernel factorises over the attention / MLP / KV gene blocks, so the posterior mean of EVERY eps-product config is one
    matrix product per KV member -- the whole fixed candidate set is scored each round (any RBF needs candidates x training
    points kernel evaluations: ~1e14 per round, which no implementation removes). Module-level lengthscales are not clearly
    better -> 3 block lengthscales kept. Stage 1 keeps the cubic RBF (its candidates are an NSGA-II population).

330. LLAMA 128K: THE KNAPSACK CANDIDATE CLOSES PART OF THE 313 GAP; THE 6-TASK CHOICE HIDES THE REST (2026-10-26 16:10;
    pooled_sel.py NOFP=1 MCKP=1 LEN=131072: current-arm picks + grid + MCKP-FP16, seed-1 choice on the 6 choice tasks; the
    FP16-arm 128K selection was never run for Llama). vs the current final: 2 better / 0 worse / 8 tie (5.93 +9.7*: knapsack
    44.1 vs 34.4; 7.16 +2.8*; 7.57 +1.8). At 6.34 and 6.75 the knapsack pick is the best candidate on seed 0 (58.5 / 65.7 vs
    56.0 / 62.4) but is not chosen: on the 6 choice tasks it ties (s0 50.2 vs 52.2, s1 49.6 vs 52.2; 54.6 vs 55.7, s1 54.2 vs
    56.6) while on the other 7 tasks it leads by 6-7 points (multikey_2 +12-18, multiquery +14-19, fwe, qa_squad). Seed 0 and
    seed 1 are independent (60-70% of per-example scores coincide, as expected for 0/1 scores). -> the 6 'most reliable' tasks
    (finding 239) are not representative of the 13-task mean for this kind of candidate: task-subset mismatch, not seed noise.
    32K simulation on existing runs (every candidate has seed 1 on all 13 tasks; subset_choice.py): mean regret to the best
    candidate on seed 0, 13-task choice vs the 6-task lists of 16K / 64K / 128K: Llama 0.28 vs 0.65 / 0.65 / 0.32 (max 1.2 vs
    3.3), Qwen 0.37 vs 0.56 / 0.49 / 0.38. TEST (registered before data): seed 1 completed to all 13 tasks on every 16K / mid
    pooled candidate (jobs 1251039-46, ~30 GPU-h); 13-task choice adopted at every length if, at 16K and 32K, it is no budget
    significantly worse than the 6-task choice in either model AND its mean regret is lower in both models (paired bootstrap
    over budgets, both models pooled, CI excluding 0). Cost: the choice runs grow 13/6 = 2.2x.

329. UNION ARM, EARLY READ BEFORE ITS SELECTION (2026-10-26 14:00; scratchpad union_cover.py; union at round 128 Llama / 144 Qwen
    of 200, the single-reference arms at 200; same stage-2 objective in all three, 314). Per 16K budget box (+-0.5%): the union
    archive already holds the lowest search objective at 13 / 19 Llama and 7 / 17 Qwen budgets (Qwen mid / high: FP16 arm still
    0.003-0.009 lower). Median attention bits of the top-10 at Llama's low budgets 4.17-4.44: 4-bit arm 2.70-2.99, FP16 arm
    2.75-3.09, union 2.65-2.83 -- the union's better-objective configs hold FEWER attention bits, the direction the loss
    under-prices for RULER (core point: loss charges attention ~188/266 of RULER). Prediction (not a decision): the union may
    not reproduce the 4-bit arm's attention-heavy Llama low-budget wins (326: 4.17, 4.35 from cur-proxy); the calibrated pick
    is the step meant to recover them. Decided only by the registered selection test (323 / union_eval.py).

328. LONG-CONTEXT SELECTION COST: THE 16K GENERATOR CHOICE DOES NOT TRANSFER -> NO-GO (2026-10-26 11:50; scratchpad
    transfer_sel.py). Purpose: the pooled choice (326) at 128K costs ~6 candidates x ~2.8 GPU-h per budget; if the generator that
    wins at 16K (cur-proxy / fp16-calib / grid / mckp ...) at a budget index also wins at the longer length, long-length selection
    would cost one seed-0 run per budget. Rule (before the run): adopt if the transferred pick is no budget worse than the full
    pooled choice at 32K and 64K in either model. Result, transferred vs full pooled choice (better / worse / tie, seed 0):
      32K  Llama 0 / 1 / 8 (4.95 -3.7*), Qwen 0 / 1 / 8 (4.93 -2.4*)
      64K  Llama 0 / 3 / 6 (5.30 -4.4*, 5.58 -2.6*, 7.25 -1.9*), Qwen 1 / 1 / 5 (4.29 -4.5*; 4.53 +6.5* is the 326 near-tie)
    -> rule failed: which generator wins depends on the length (Llama 5.30 at 64K is the knapsack's K-to-weights trade, 321 B,
    absent at 16K), as the price model in 296 does not extrapolate. Long-length selection keeps its own seed-1 runs.

327. OPERATIONS -- WHY THE UNION STAGE-2 HELPERS KEPT LEAVING, AND THE FIX (2026-10-26 07:25; utils/awq_pool.py serve_files).
    Both union masters went 'silent' for ~1 h (Llama round 62 took 3929 s instead of ~280 s; Qwen rounds 61-66 ran on the local
    worker only, ~590 s), every helper exited on MASTER_GONE, and helper results computed in 9 s reached the master 63 min later.
    The master's heartbeat thread was blocked inside os.replace() of pool_q/master.json (Qwen: master.json.tmp<pid> left at
    06:21:47, master.json frozen at 06:21:45). It resumed ~90 s (one NFSv4 lease) after the last helper exited: Llama helpers out
    07:09:45 -> bridge back ~07:11; Qwen helpers out 07:21:45 -> master.json rewritten 07:23:11. The helpers re-opened master.json
    every second to read the heartbeat, and the shared-file-system state they held blocked the master's rename over it.
    FIX: helpers read the master's liveness from master.json's mtime (stat, no open) and re-read spec.json only when its mtime
    changes (a restarted master rewrites it). The master side is unchanged, so running masters accept the new helpers.
    Resubmitted 3 helpers per model (1248877-82). Before the fix the stall had hit only the two union runs (1 of 113 masters'
    logs shows a >40 min 'no result'), so the fix should not change any earlier arm's results.
    09:30 -- THE MIRROR CASE: two of the new Llama helpers (both on n59, the node of the Qwen master) froze at 08:48 in
    uninterruptible NFS sleep (D state), one with its heartbeat temp file left (os.replace over helpers/<hid>.json, which the
    master opens every 2 s); the master retried their bundles after 600 s, so only speed was lost (Llama rounds 410 s instead of
    290 s). The mount is nfs4.2 hard with fsc. Rule: on this cluster a rename over a file that another node keeps opening can hang
    either side. Cancelled both (they exited cleanly), resubmitted 2 helpers excluding the master nodes n56 / n59 (1249235-36).
    For the next stage-2 runs the protocol should keep every cross-node read to stat / listdir (state in file names + mtimes).
    11:38 -- a third hang (helper 1249235 on n52, heartbeat rename at 10:47) -> it is not node-specific. Watchdog (scratchpad
    helper_watchdog.sh, log cpu_jobs/actquant_twin/helper_watchdog_union.log): every 5 min, a helper whose heartbeat is > 15 min
    old is cancelled by exact id and replaced (master nodes excluded); it exits when no master of the arm runs.
    10-27: the stat-based helper passes the CPU protocol test (tests/test_awq_pool_queue.py: ALL OK -- results exact, a
    SIGKILLed helper's bundles retried, a rejoined helper exits after close()). Union run total: 2 watchdog replacements.

326. CORRECTION + COMBINED SELECTION: BOTH REFERENCES' CANDIDATES + THE KNAPSACK PICK -- NO BUDGET WORSE, 12 BETTER (2026-10-26).
    CORRECTION to 318 (pooled), 322 and 325: my offline choice scripts compared candidates' seed-1 means over DIFFERENT task sets
    (6-task choice runs vs 13-task runs of the grid picks); the pipeline (eval64k.py) compares on the SHARED tasks. Redone on
    shared tasks:
      322  argmax seed-1 regret: Llama 4-bit 0.14 / FP16 0.07, Qwen 4-bit 0.26 / FP16 0.22 (not 0.81 / 1.19) -> the one-seed
           choice costs little in both models; 13 tasks: Llama 0.03, Qwen 0.17; the significance-gated rule is worse everywhere
      318  pooled both references + grid at 16K: Llama 2 / 0 / 17, Qwen 2 / 0 / 15 (not 1 / 2) -- the Qwen 'losses' were the artifact
      325  knapsack candidate: Llama 6 / 0 (both arms), Qwen 4-bit arm 2 / 0 (4.75 +1.9*, mid 4.66 +1.6*), FP16 arm 0 / 0
    COMBINED (candidates = both references' objective + calibrated picks + shared grid pick + MCKP-FP16 pick; seed-1 choice on
    shared tasks; seed 0 vs the current finals):
      16K + mid   Llama 5 better / 0 worse / 14 tie (4.35 +4.2*, 5.25 +1.3*, 5.42 +1.8*, mid 5.33 +1.5*, 5.51 +1.1*)
                  Qwen  3 / 0 / 14 (4.21 +2.7*, 4.75 +2.2*, mid 4.66 +1.6*)
      32K         Llama 2 / 0 / 8 (4.79 +4.1*, 5.93 +1.6*); Qwen 1 / 0 / 9 (4.93 +1.9*; complete 10-26 09:35)
      64K         Llama 1 / 0 / 9 (5.30 +4.4*); Qwen 0 / 0 / 9
    POOLED vs THE FP16-REFERENCE ARM ALONE (the method the user chose, 10-24): 16K + mid Llama 5 / 1 / 12, Qwen 0 / 0 / 9;
    32K Llama 2 / 0 / 8, Qwen 0 / 0 / 8; 64K Llama 5 / 0 / 5, Qwen 0 / 1 / 3. The two losses are near-ties on the choice seed:
    Llama mid 4.26 (-3.9*) and Qwen 64K 4.53 (-6.5*: seed 1 on the 6 choice tasks fp16-calib 52.9 vs knapsack 53.1 -> knapsack
    picked; seed 0 57.9 vs 51.4). More candidates = more near-ties for one noisy seed to break (winner's curse); shrinkage (154)
    and GP best-arm identification (297) were already rejected, so the remaining lever is the candidate set itself -> the union
    arm (one search over both references' sets) is the test that can remove the extra archive.
    FP16-REFERENCE ARCHIVE ONLY + grid + knapsack (no 4-bit-reference candidates) vs the current finals: 16K + mid Llama 5 / 2 / 12,
    Qwen 3 / 1 / 13; 32K 2 / 1 / 7, 1 / 0 / 7; 64K 1 / 2 / 7, 0 / 0 / 9 -> 6 budgets worse. The no-loss result needs what the
    4-bit-reference search finds (Llama low budgets, attention-heavy picks, 317); whether the union search finds it too is 323's test.
    -> no budget worse in either model, 12 significantly better. The candidate generators are complementary: the 4-bit-reference
    archive wins Llama's low budgets, the FP16-reference archive Qwen's and Llama's mid budgets, the knapsack the additive
    mid / high regime; the benchmark-aware choice (one seed, ~0.1-0.2 points of choice regret) picks among them. The union arm
    (one stage 2 over both references' sets, 323) tests whether one search can replace the two archives.

325. THE KNAPSACK PICK AS AN EXTRA SELECTION CANDIDATE: LLAMA 6 BETTER / 0 WORSE, QWEN NO CHANGE (2026-10-26; test of 324;
    scratchpad mckp_cand.py). Per budget, candidates = the arm's objective / calibrated picks + the shared split-grid pick, plus
    the MCKP-FP16 pick; seed 1 (6 tasks; 13 at 32K) chooses, seed 0 scores; vs the same rule without the knapsack candidate
    (16K, mid, 32K, 64K):
      Llama 4-bit arm  better 6 / worse 0 / same 33: 16K 5.25 +1.3*, 5.42 +1.4*, mid 5.33 +1.6*, 5.51 +1.1*, 32K 5.93 +2.0*,
                       64K 5.30 +4.4* (other switches n.s.: +0.8, -0.2, +0.1, +0.9, +2.2, -1.2, ...)
      Llama FP16 arm   better 6 / worse 0 / same 33: 16K 5.25 +1.7*, 5.42 +1.5*, mid 5.51 +1.1*, 32K 5.93 +1.2*, 64K 5.58 +2.6*, ...
      Qwen  both arms  better 0 / worse 0 (switches only at 32K, all n.s.)
    -> pre-fixed rule (no budget significantly worse, >= 1 better) MET: the knapsack pick fills exactly the regime where the
    additive single-module model is right (Llama mid / high budgets, 64K 5.30) and the seed-1 choice rejects it where it is
    wrong (low budgets). Method change: selection candidates += the MCKP-FP16 pick (its per-module marginals cost ~2.9k evals
    once per model, like one stage-1 search; one extra seed-1 run per budget where it differs). NOTE for the paper: at those
    budgets our final IS the knapsack's config, so 'ours vs MCKP' is not an independent comparison there -- report the hybrid
    honestly (search covers the non-additive low budgets, the knapsack the additive regime, the benchmark-aware choice decides).

324. MCKP-FP16's EDGE IS NOT AN AGGREGATE EXCHANGE: V -> WEIGHTS AND KV -> WEIGHTS MOVES AROUND OUR FINALS GAIN NOTHING (2026-10-26;
    tests of 321). Equal-memory moves around the current finals, paired RULER seed 0 vs base (pooled over budgets, *: 95% CI),
    with the stage-2 objective change:
      16K V pays (refv)   Llama 4.89 / 5.25 / 5.42: v->attn +0.30 [-0.25, +0.85] (loss +3.5%), v->mlp +0.09 (loss -0.1%)
                          Qwen 4.75 / 5.12 / 5.30:  v->attn +0.54 [-0.51, +1.70] (loss -0.5%), v->mlp -0.16 (loss +0.2%)
      Llama 64K (refw)    kv->w -1.53* (5.86 -3.5*; loss +7.6%), w->kv -9.64* (5.03 -20.4*; loss +18.3%), mlp->attn -2.39*
                          (5.03 -6.4*; loss +3.6%)
    Pre-fixed rule (321: RULER CI > 0 while the objective calls the move worse, >= 2 budgets per model) -> NONE. Moving V bits
    or KV memory into weights in aggregate does not reproduce the knapsack's +1-2 (16K) or +4 (64K 5.30); with 315 (per-layer
    K placement: MCKP rho 0.65 vs ours 0.51) the knapsack's edge is its PER-LAYER placement of many parts at once, not one
    aggregate price. Next (running): the MCKP-FP16 pick as an extra selection candidate (seed-1 runs on the knapsack picks at
    16K / mid / 32K / 64K) -- a cheap complementary candidate generator for the regimes where the additive single-module
    model is right; rule: selection with the knapsack candidate vs without, no budget significantly worse, >= 1 better.

323. THE FP16 REFERENCE HELPS QWEN AND HURTS LLAMA AT LONGER CONTEXT; POOLING BOTH REFERENCES' CANDIDATES LOSES NOWHERE AT 64K
    (2026-10-25). FP16-reference arm (joint-scale band) with full selection vs the 4-bit-reference finals, RULER seed 0:
      Qwen  32K better 2 (4.35 +2.3*, 4.93 +1.9*) / worse 1 (5.08 -2.4*) / tie 7;  64K better 1 (4.53 +6.5*) / 0 / 3 resolved
      Llama 64K better 0 / worse 5 (5.03 -3.7*, 5.86 -2.6*, 6.14 -2.2*, 6.70 -1.6*, 7.25 -1.6*) / tie 5
    (16K: Llama 3 / 3 / 12, Qwen 1 / 0 / 8, finding 318). Offline pooled selection (both arms' objective + calibrated picks
    + shared grid, seed-1 choice, seed-0 score) at 64K: Llama 0 / 0 / 10 (seed 1 keeps the 4-bit candidates), Qwen 1 / 0 / 8
    (4.53 +6.5* from the FP16 calibrated pick) -- the reference that helps differs by model and length, the benchmark-aware
    choice between both references' candidates gets the better one. -> launched the principled version (stage 1 is about
    coverage): stage 1 under BOTH references, every axis' set = union of the 4-bit and FP16 sets (Llama attention 5247 / MLP 7125
    / KV 10619 members; Qwen 6530 / 7907 / 7900), stage 2 moo4_union 50 x 200 over their product, then the usual selection
    (gbg16_driver.sh UNION=1; chain_union_{Llama,Qwen2.5}.log). Rule: union finals vs the better of the two single-reference
    finals per budget -- no budget significantly worse in either model at 16K / 32K / 64K.

322. [CORRECTED by 326: my simulation mixed task sets; Qwen regret is 0.22-0.26, not ~1] SELECTION NOISE: WHO PAYS FOR THE ONE-SEED CHOICE (2026-10-25; user: "how should we improve ours?"; scratchpad
    sel_rule.py, offline). Budgets at 16K + mid with >= 2 distinct candidates (objective / calibrated / split-grid pick); the
    choice uses seed 1 (6 tasks), the outcome is seed 0; regret = best candidate's seed 0 - chosen candidate's seed 0:
                                    argmax seed 1 (current)                   keep the objective pick unless another beats it
                                                                              on seed 1 with a paired CI excluding 0
      Llama 4-bit arm  (18)         mean 0.14, max 1.0, best picked 10 / 18    0.33, 2.7, 12 / 18
      Llama FP16 arm   (19)         0.07, 0.9, 17 / 19                         0.82, 7.4, 12 / 19
      Qwen  4-bit arm  (17)         0.81, 5.6, 8 / 17                          0.72, 5.6, 8 / 17
      Qwen  FP16 arm   (17)         1.19, 4.8, 6 / 17                          0.27, 1.3, 10 / 17
    -> for Llama the choice among candidates is already near-optimal (its losses are candidate quality, 317); for Qwen the
    one-seed choice costs ~1 point on average (up to 5), and gating on significance helps Qwen but hurts Llama -- not a
    model-independent rule. Running: seed 1 completed to all 13 tasks on the FP16 arm's candidates at 16K / mid (s1full13,
    1245713-20) -> does a 650-example choice cut Qwen's regret without hurting Llama? (rule: lower mean regret in both models).

321. WHERE AND WHY MCKP-FP16 BEATS OUR FINAL (2026-10-25; user: "why does fp16 MCKP win a lot in some cases?"; scratchpad
    mckp_wins.py; every budget with MCKP - ours significant, RULER seed 0; objective = our stage-2 objective on the search docs):
    (A) short context, mid / high budgets (+1.1 .. +1.9): Llama 16K 5.25 / 5.42 / mid 5.33 / 5.51, 32K 5.93; Qwen 16K 4.75, mid
        4.66. MCKP holds FEWER V bits (Llama 2.22-2.56 vs ours 2.50-3.28; Qwen 2.64-2.86 vs 3.96) and spends them on K (to the
        maximum, 100% kept) and weights; the tasks are cwe / fwe / qa_squad / qa_hotpot (Qwen 4.66: qa_hotpot +18, qa_squad +16).
        Our objective rates OUR config better at 5 of 6 (Llama 5.25: 0.424 vs 0.440; Qwen 4.66: 0.544 vs 0.594) -> the objective
        pays for V bits that RULER does not pay for at these budgets.
    (B) Llama long context (+2.8 .. +9.7): 64K 5.30 +4.4, 128K 5.93 +9.7, 6.75 +3.2, 7.16 +2.8. MCKP moves memory from K (bits /
        kept channels) into weights (128K 5.93: MLP 2.85 vs 2.52, K kept 62% vs 73%; 6.75: attention 3.83 vs 3.62, MLP 3.30 vs
        2.88, K 2.44 vs 2.84 bits); tasks multikey / multiquery / vt / qa. Our objective is indifferent (6.75: 0.676 vs 0.678;
        7.16: 0.528 vs 0.533) or prefers ours strongly (5.93: 1.087 vs 1.265) -> the 4K objective over-prices K at long context
        (293, 313).
    Why the knapsack lands there: its FP16 single-module marginals price V very low (Llama 2-bit V 0.004 vs K 0.042, MLP 0.044,
    attention 0.032) and it spends memory along that price; where RULER agrees (mid / high budgets, long context) it wins,
    where additivity breaks (low budgets) it loses by 5-15. Tests started 10-25: V-pays equal-memory moves around our finals
    (kv_share_mk.py MOVESET=vpay: v->attn / v->mlp, Llama 4.89 / 5.25 / 5.42, Qwen 4.75 / 5.12 / 5.30; objective + RULER@16K,
    refv) and the existing W <-> KV moves at Llama 64K (refw kv->w / w->kv / mlp->attn, 5.03 / 5.86 / 6.70; RULER@64K).
    Rule (fixed now): a move that gains on RULER (CI > 0) while the objective calls it worse, at >= 2 budgets per model, is a
    mispricing to fix in the method (stage-1 / stage-2 objective or selection).

320. FINAL MATRIX, FIRST COMPLETE READ (2026-10-25 06:00; frozen method = 4-bit-reference stage 1 + 4-D stage 2 + current selection;
    final_matrix.py, fm3_eval.py). Counts are BASELINE better / worse / tie vs our final, paired (*: 95% CI), RULER seed 0:
                   16K      16K mid  32K      64K      128K
      Llama MCKP   2/4/4    2/3/4    1/2/7    1/3/6    3/1/6       uniform 0/10/0  0/9/0  0/10/0  0/8/2   (128K not run)
      Qwen  MCKP   1/0/8    1/1/6    0/0/10   0/1/8    0/5/4       uniform 0/7/2   0/8/0  0/10/0  0/8/1   (128K not run)
    LongBench-E / HELMET @16K at 3 budgets (macro over tasks, ours | MCKP - ours | uniform - ours):
      Llama  LBE   4.35 38.4 | -0.6 | -34.5*    4.89 52.4 | -0.6 | -3.4*    5.42 53.5 | +0.1 | -3.2*
             HEL   4.35 53.3 | -4.6* | -51.1*   4.89 68.1 | -1.9* | -2.5*   5.42 71.5 | +0.7 | -0.5
      Qwen   LBE   4.21 43.4 | -3.1* | -28.6*   4.75 47.9 | +2.4* | +0.9*   5.30 50.6 | +0.7* | -1.8*
             HEL   4.21 54.0 | -3.9* | -38.7*   4.75 65.0 | +2.4* | -1.7*   5.30 67.6 | +1.3* | -4.3*
    -> Ours dominates the LOW budgets on every benchmark (RULER +5-15, HELMET +4-5, LongBench-E +3 over MCKP-FP16; uniform collapses
    where only 2-bit weights fit) and is similar at most mid / high budgets; MCKP-FP16 is better by 1-4 points at a minority of
    mid / high budgets: Qwen 4.75 on all three benchmarks (+1.9 / +2.4 / +2.4) and 5.30 on LBE / HELMET (+0.7 / +1.3), Llama
    16K 5.25 / 5.42 RULER (+1.3 / +1.8), and Llama long context (64K 5.30 +4.4, 128K 5.93 / 6.75 / 7.16; 313). The success
    criterion (better or similar everywhere) therefore FAILS at those budgets; they are the paper's limitation, together with
    selection cost at 128K (PROJECT cost table). Uniform beats ours once (Qwen 4.75 LBE +0.9*). Joint-search (NSGA-III) baseline
    running (iter ~300 / 500).

319. P1 -- PART-PRICE MOVES CLOSED: NO PART IS MISPRICED BY THE LOSS ON ANY BENCHMARK AT 16K (2026-10-25; kv_share_mk.py
    MOVESET=num: one part up -- attention W / K bits / V bits / K channels / V channels -- the MLP pays, equal memory, around the
    current finals at 2 budgets per model; paired variant - base, macro over tasks, *: 95% CI):
                       RULER@16K                      HELMET@16K                     LongBench-E (9 / 8 of 12 runs)
      Llama 4.35 / 5.07  attn -3.1 / -0.1 (pooled -1.6*)  attn -1.8* / -0.2              attn +0.7 / -0.1
                         kdim -2.7* / -0.7                kbits -1.2, vbits -2.9*,       kbits -0.5 / -0.5, vbits -0.7,
                         kbits / vbits / vdim n.s.        kdim -2.1* (5.07: no room)     kdim -0.2, vdim +0.3
      Qwen 4.21 / 4.93   attn +0.6 (4.93 pending)         4.21 all n.s.; 4.93 vbits -0.7*,  attn -0.6 / -0.7*, kbits -0.6*,
                                                          kdim -0.9*, vdim -1.3*          others n.s.
    and the loss calls every move worse (+0.5 .. +6%). Pre-fixed rule (a part is mispriced if a benchmark GAINS with CI > 0 while
    the loss calls the move worse, on >= 2 benchmarks in both models) -> NONE: no move gains significantly on any benchmark; the
    MLP bits are worth at least as much as any other part at these budgets. -> no further split / selection dimension from part
    prices. Note the benchmarks disagree in sign on Llama attention at 4.35 (RULER -3.1, HELMET -1.8*, LongBench-E +0.7 n.s.) --
    per-benchmark preferences are real but small, within one seed's detectable difference. The remaining runs finish for the
    per-task analysis only.
    COMPLETE LongBench-E (10-25 09:00, 12 / 12 each): Llama all n.s. (5.07: -0.5 .. +0.0); Qwen 4.93 kbits +0.3, vbits +0.2, kdim
    +0.3 n.s., vdim +0.34* -- the one significant gain, where the loss also calls the move better (-0.2%) and HELMET calls it
    worse (-1.3*) -> not a mispricing; the rule's outcome is unchanged.

318. [pooled numbers CORRECTED by 326: shared-task choice] P1 -- FP16 REFERENCE WITH FULL SELECTION, BOTH MODELS ON THE JOINT-SCALE BAND: A TIE WITH THE CURRENT METHOD AT 16K (2026-10-24 21:30).
    Purpose: the user's decision to use the FP16 reference (10-24) needs the arm to be better or similar at every budget. RULER@16K
    seed 0 vs the current finals, 16K + midpoint budgets (Llama 19, Qwen 17), paired (*: 95% CI):
      FP16 arm alone (objective / calibrated / shared grid, seed-1 choice)   Llama 3 better / 3 worse / 12 tie;  Qwen 1 / 0 / 8
                                                                            (Qwen 8 budgets not resolved by the judge's lookup)
      pooled candidates of both references + grid                          Llama 2 / 0 / 17;  Qwen 1 / 2 / 14 (4.03 -5.6*, 4.93 -2.3*:
                                                                            the shared grid wins the 6-task seed 1, loses on seed 0)
      pooled candidates, no grid                                           Llama 2 / 2 / 15 (4.71 -3.9*, mid 4.80 -2.7*: the current
                                                                            final there IS the grid pick);  Qwen 2 / 0 / 15
    The pre-fixed rule (no budget significantly worse in either model) is met by none of the variants; wins and losses balance
    (3-4 better vs 2-3 worse of 36 budgets) and sit near the one-seed detectable difference. The differences between variants
    come from the seed-1 CHOICE (6 tasks, 3-5 candidates -> winner's curse), not from the candidates. Conclusion: at 16K the
    FP16 reference is SIMILAR to the 4-bit reference in our pipeline; it changes per-layer K placement (315, 317) but not the
    benchmark outcome beyond selection noise. Decision pending with the user (their call on the reference): keep the frozen
    4-bit-reference method (all lengths measured) and report FP16 as an ablation, or adopt FP16 and re-run the 32K / 64K / 128K
    selections of the FP16 arms.

317. P1/P2 -- WHY THE FP16-REFERENCE ARM STILL LOSES AT LLAMA 4.17 / MID 4.62 AFTER FULL SELECTION, AND POOLING BOTH REFERENCES
    (2026-10-24; user: "why does our fp16-ref method show lower accuracy than 4-bit ref?"; scratchpad fp16_loss_why.py,
    kvset_place.py, pooled_sel.py). Full selection (objective / calibrated / shared split-grid pick, seed-1 choice on 6 tasks),
    RULER@16K seed 0 vs the current finals: Llama better 3 / worse 3 / tie 12; Qwen (partial) 3 / 0 / 6.
    (a) 5.25 -1.3*: selection noise -- seed 1 chose the SHARED grid config (90.3); the FP16 arm's own calibrated pick ties (91.2
        vs 91.6).
    (b) 4.17 -8.0* and mid 4.62 -6.2*: the picks are equal on the objective (4.17: 1.554 / 1.603 vs 1.552; 4.62: 0.828 vs 0.824)
        and every FP16-arm candidate is lower on BOTH seeds (4.17 seed 1: 22.7 / 23.3 / 10.5 vs 28.5) -> the FP16 archive lacks
        a config as good at these budgets. Attention is equal at 4.17 (2.74 vs 2.76); what differs is K precision (bits x kept)
        in the 8 layers most K-sensitive from FP16 (MCKP marginals): 2.30 vs 2.95 (4.17), 3.25 vs 3.45 (4.62), 3.88 vs 4.00
        (5.25). Losses sit in the K-heavy tasks: 4.17 fwe 11 / 35, single_3 10 / 36, refusal 43 / 6; 4.62 cwe 11 / 31, vt 78 / 88,
        multikey_3 76 / 94, wrong 76 / 41. Tokens: fwe 'khzcrl, neq, and lo.' (fragments), cwe lists of stop words ('a the this
        and ...'), multikey_2 '5308335' for '5318335', multikey_3 refusal after a wrong uuid.
    (c) Source = the stage-1 KV set. Per eff-KV-bits bin, K precision in those 8 layers, 4-bit-ref set vs FP16-ref set:
        1.4-1.8: 2.48 vs 2.11, 1.8-2.2: 3.13 vs 2.82, 2.2-2.6: 3.42 vs 3.25, 2.6-3.0: 3.61 vs 3.65, 3.0-3.6: 3.81 vs 3.93 (other
        layers equal) -> at LOW KV budgets the FP16-background KV search protects the K-sensitive layers less, at high budgets
        more. Likely why (not tested): the KV search measures KV configs with the background weights; at low budgets the
        deployed weights are 2-2.7 bits, closer to the 4-bit background than to FP16, so the 4-bit background prices K errors in
        those layers closer to how the deployed model feels them. No single reference fits every budget.
    (d) Offline, no new runs: selection over the POOLED candidates of both arms (FP16 proxy / calib, 4-bit proxy / calib, shared
        grid), seed-1 choice, seed 0 score -- vs the current finals: Llama better 2 (4.35 +4.2*, mid 5.33 +1.5*), worse 0, tie 17;
        Qwen better 3 (4.21 +3.4*, mid 4.12 +2.9*, mid 5.21 +1.6*), worse 2 (4.03 -5.6*, 4.93 -2.3*, both the shared grid winning
        seed 1 = winner's curse with 5 candidates). -> pooling both references' archives keeps the FP16 gains and removes Llama's
        losses; the remaining risk is seed-1 noise growing with the candidate count. Pre-fixed judgement after Qwen's joint-band
        FP16 arm: pooled (FP16 joint-band + 4-bit) candidates, proxy + calib of each (grid dropped if it is the only source of
        losses), no budget significantly worse than the current finals in either model.

316. P1 -- WHERE AND WHY THE FP16-REFERENCE KNAPSACK BEATS THE ALL-4-BIT ONE; 307's ATTRIBUTION IS CONFOUNDED WITH THE SCORING
    WINDOW (2026-10-24; user: "I still don't understand where fp16-ref MCKP outperforms 4-bit-ref MCKP, analyse more"; scratchpad
    mckp_where.py / mckp_prices.py, fig visualize/mckp_ref_where.png via cpu_jobs/actquant_twin/mckp_ref_fig.py).
    (a) WHERE, RULER@16K seed 0 (4-bit ref -> FP16 ref, * at every budget): Llama 4.17 18.4->35.0 ... 4.89 78.1->87.7, 5.07
        82.0->90.3, 5.25-5.78 84.4->92.9-93.8; Qwen 4.03 67.7->75.8 ... 4.75 83.3->89.8, 5.12-5.66 86.1->90.8-91.5. Two regimes:
        low budgets -- the 4-bit knapsack starves K (Llama 2.09-2.31 bits / 68-75% kept vs 2.47-3.34 / 76-97%); high budgets --
        it STOPS USING MEMORY: the same config from 5.25 GiB (Llama) / 5.12 GiB (Qwen) up, so its RULER is flat at 84.4 / 86.1
        while the FP16 knapsack keeps buying K (to 4.0 bits, all channels), attention (3.9) and V.
        Tasks (mean over 16K budgets): Llama cwe +37.5, vt +19.2, multikey_3 +15.1, fwe +12.5, multivalue +10.3, multikey_2 +10.0;
        Qwen cwe +19.1, multikey_3 +11.9, vt +9.7, fwe +6.8; single-needle tasks ~0. Examples: fixed 1249 / broken 268 (Llama),
        1091 / 462 (Qwen), mostly partial -> correct (784 / 701) and wrong -> correct (364 / 322). Token level: the 4-bit
        picks find the right place and corrupt the COPY (uuid '7401c0b9-ad7b-4e4a-bca2-...' for '7401c0b9-ad7b-4cd5-bc31-...',
        multivalue '586-5092' / '990749', vt loops 'NRS, NRS, NRS ...' or invented names); the FP16 picks copy exactly.
    (b) WHY -- what each knapsack can see. The two runs differ in the reference AND the scoring window (4-bit: stride 32 / last
        128 tokens; FP16: stride 128 / last 512). Share of single-module marginals <= 0 (clamped to 0 = priced as free) for
        attention / MLP / K / V: Llama 4-bit/128 35 / 25 / 20 / 53%, FP16/512 0 / 0 / 0 / 6%; Qwen 4-bit/128 30 / 26 / 18 / 33%,
        4-bit/512 (2609270141, the control) 18 / 12 / 2.5 / 7%, FP16/512 0 / 0 / 0 / 0%. K vs MLP price (mean 2-bit marginal
        ratio): Qwen 0.74 -> 2.05 (window) -> 1.31 (reference); Llama 0.39 (4-bit/128) -> 0.94 (FP16/512). The resulting Qwen K
        bits at 4.93 GiB: 2.79 (4-bit/128) -> 3.39 (4-bit/512) -> 3.96 (FP16/512); saturation from 4.75 -> 5.30 -> none.
        -> Two effects, both about what the marginals RESOLVE: the longer scoring window makes K (and V) damage visible (it
        shows over long copied answers), and the FP16 reference removes the remaining invisibility (every marginal > 0), so
        the DP never runs out of things to buy. 307 credited both to the reference.
    (c) Running (pre-fixed reading: the share of the 4-bit -> FP16 RULER gain that the 4-bit/512 knapsack already recovers =
        the window's share): RULER@16K of the Qwen 4-bit/512 picks (mckp4b512, 1237088-89); Llama has no 4-bit/512 run ->
        marginals measured now (search_mckp.sh MCKP_REF=max, gov_smargin_pp512_s128_chat, 1237087), then picks + RULER.
    (d) Control result, Qwen RULER@16K (10-24 07:00, 12 of 15 picks): 4-bit/128 -> 4-bit/512 -> FP16/512 = 4.03 67.7 / 72.2 / 75.8,
        4.21 73.8 / 77.4 / 81.6, 4.39 82.4 / 81.4 / 84.8, 4.57 83.5 / 83.8 / 87.2, 4.75 83.3 / 84.7 / 89.8, 4.93 85.4 / 86.7 / 91.2,
        mid 5.02 86.1 / 89.2 / 91.1 -> the window carries about half of the gain at the lowest budgets (56%, 46%) and ~10-25% at
        4.4-4.9 GiB; the reference carries the rest (most of it at mid / high budgets, where the 4-bit knapsack saturates).
        COMPLETE (10-24 12:15): 5.12-5.66 86.1 -> 89.4-90.1 -> 90.8-91.5 (window 66-74%), mid 5.21-5.57 window 72-79%; median
        window share 51% (16K) / 73% (mid). Window and reference contribute about equally overall: the reference dominates at
        4.4-4.9 GiB, the window at the lowest and the high budgets.
        Llama (4-bit/512 marginals 2610240646, 10-24 13:15): 4.17 18.4 / 25.3 / 35.0 (window 42%), 4.35 46.8 / 48.3 / 58.8 (12%),
        4.53 62.8 / 67.0 / 70.5 (54%), 4.71 70.0 / 83.0 / 82.2 (106%), 4.89 78.1 / 87.6 / 87.7 (99%), 5.07 82.0 / 88.3 / 90.3 (76%),
        5.25-5.78 84.4 -> 88.7-90.2 -> 92.9-93.8 (51-64%); median window share 60%. Window K price 0.0047 -> 0.0134 (K / MLP 0.39 ->
        1.15), K bits 2.09-2.47 -> 2.31-3.34. -> In both models the scoring window explains about half or more of the knapsack's
        "FP16-reference" gain; the reference itself matters most at Llama's lowest budgets (4.17 / 4.35) and Qwen's 4.4-4.9 GiB.
    Caveat: the Qwen 4-bit/512 run is from 09-27 (same AWQ table / rotation / sink / smargin protocol, base loss 0.288 vs 0.299).
    For our method: stage 2 already scores whole configs at stride 128 / last 512 against the FP16 teacher -- both fixes are
    in place there, which is why our finals already hold the FP16 knapsack's K (315).

315. P1 -- THE K EFFECT OF THE FP16 KNAPSACK IS ALREADY IN OUR FINALS; WHAT THE FP16 REFERENCE ADDS IN OURS IS PER-LAYER K PLACEMENT
    (2026-10-24; user: "why does the effect of K work well in MCKP, not in ours?"; scratchpad k_three.py, k_place.py). RULER@16K
    seed 0 [K bits / K kept / V bits] {cwe vt multikey_3}, 4-bit-reference knapsack | FP16-reference knapsack | our final:
      Llama 4.71   70.0 [2.28/.73/2.03] {3 49 42}  | 82.2 [3.25/.93/2.06] {5 73 84}   | 87.1 [3.34/.95/2.25] {41 90 94}
            5.25   84.4 [2.47/.77/2.06] {22 81 90} | 92.9 [3.72/1.0/2.28] {76 95 100} | 91.6 [3.66/.98/2.91] {66 96 100}
            5.60   84.4 (same config)               | 93.8 [4.00/1.0/2.69] {84 100 100}| 93.0 [3.69/.98/3.28] {79 98 98}
      Qwen  4.21   73.8 [2.57/.79/2.04] {19 78 40} | 81.6 [3.89/.99/2.50] {28 84 78}  | 80.2 [3.07/.87/2.39] {21 87 56}
            4.75   83.3 [2.79/.83/2.11] {45 72 80} | 89.8 [3.96/1.0/2.86] {56 96 88}  | 87.9 [3.93/.98/3.96] {53 93 84}
    The "K effect" (+8-9 points, cwe 22 -> 76-84) is the 4-bit -> FP16 switch of the KNAPSACK: its marginals are single-module
    changes from the reference, and from an all-4-bit model 2-bit K in one layer costs 9x less loss (Llama mean 0.0047 vs 0.0416;
    Qwen 0.0116 vs 0.0788), so that DP keeps K at 2.1-2.8 bits. Our pipeline never had that blindness at the decision step:
    stage 2 scores whole configs against the FP16 teacher, so our finals already hold K at the FP16 knapsack's level (Llama
    3.3-3.7 bits / 93-98% kept) and score like it on the key-precision tasks. The remaining edge of MCKP-FP16 (Llama 5.25 / 5.42
    -1.3 / -1.8, Qwen 4.75 -1.9) is K pushed to the maximum (4 bits, all channels) paid by V (2.3 vs 2.9 bits), visible in cwe.
    What the reference does change inside ours is PER-LAYER K placement: Spearman(per-layer K bits x kept, FP16 per-layer K
    sensitivity), mean over 16K budgets -- Llama MCKP-FP16 +0.65, our final +0.51, objective pick 4-bit stage 1 +0.53, FP16 stage
    1 +0.55; Qwen our final +0.12, objective pick 4-bit stage 1 +0.13, FP16 stage 1 +0.51 (the 4-bit and FP16 per-layer K
    sensitivities rank-correlate only +0.33 Llama / +0.68 Qwen). So the FP16 stage-1 reference puts K precision in the layers
    that need it -- strongly for Qwen (its 4 wins, 309), barely for Llama -- while the amount of K was already right.

314. P1 -- STAGE 2 ALREADY SCORES AGAINST THE FP16 MODEL; THE FP16 REFERENCE'S STAGE-1 EFFECT DOES REACH IT (2026-10-24; user: "is the
    problem that the fp16 ref is not used in stage 2 while the effect is in stage 1?"). The reference is a stage-1 notion (what
    the parts not being searched are fixed to); the stage-2 objective scores every FULL config against the FP16 (bf16) teacher.
    Check (scratchpad mckp_cover_fp16.py): per budget, the MCKP-FP16 pick's stage-2 objective (search documents, mckpdiag) vs
    the best stage-2 objective in the box of each archive, and how many box configs are at least as good:
      Qwen 16K   5.12: MCKP 0.383 | 4-bit-ref archive best 0.385 (0 configs <= MCKP) | FP16-ref archive 0.367 (9)
                 5.30: 0.323 | 0.326 (0) | 0.313 (4);   4.75 / 4.93: 15 / 4 vs 36 / 15 configs
      Qwen 128K  5.87 / 6.17 / 6.48 / 6.78: 4-bit archive 0 / 0 / 0 / 0 configs <= MCKP, FP16 archive 10 / 12 / 1 / 1
      Llama 16K  both archives reach MCKP at 4.89-5.60 by a hair (1-10 configs; 5.78: 4-bit 2, FP16 0); 128K >= 7.57: 0-1 each
      Llama 128K 5.93 / 6.34: 75 / 52 configs of the 4-bit archive (77 / 53 FP16) beat MCKP on the objective, yet MCKP wins RULER
                 by 9.7 / 2.5 there (290: objective bias at those two budgets)
    -> the FP16 reference in stage 1 DOES carry into stage 2 where it matters for coverage: Qwen's FP16-reference archive reaches
    (and beats on the objective) the knapsack's configs at the high 16K and 128K budgets the 4-bit archive cannot reach. For Llama
    the two archives cover the same. What stays is the objective's own blind spot -- equal objective, different RULER through
    attention (310, fig fp16ref_d1.png) and Llama's 128K KV-vs-weight price (293) -- which no choice of stage at which the FP16
    model enters can fix (the only other way to "use the reference in stage 2" is MCKP's additive marginal sum, which 290 found
    is no guide: it predicts MCKP better even where it loses by 10). Caveat: archive values are minima over many searched configs
    (optimistic); the 1-10-config margins at high budgets are within that bias.

313. P2 -- THE LLAMA LONG-CONTEXT GAP: THE CLOSING CONFIGS ARE IN THE ARCHIVE BUT NO CHEAP SIGNAL REACHES THEM -> LIMITATION,
    METHOD FROZEN (2026-10-24). Purpose: the week-1 fix (PROJECT 5b) for the one region where our finals trail the best measured
    config by more than the detectable difference (Llama 64K 5.03 / 5.30 / 5.58, 128K 5.93 / 6.34 / 6.75 / 7.16).
    (a) Gap test (gapnear: the 2 archive configs nearest the best-known config per budget, RULER seed 0). 64K complete: within the
        detectable difference of the best at 5.03 (#1, objective rank 10 / 239) and 5.58 (#4 / #5, ranks 29 / 38 of 381), not at
        5.30. 128K on 9-10 of 13 tasks: within at all four -- 5.93 #0 (rank 80 / 222, objective x1.18 of the box best; +10.7 over
        our final on those tasks), 6.34 #3 (rank 34), 6.75 #4 (rank 27), 7.16 #6 (rank 1 = the plain objective best, +2.5 over
        our final). They hold weight bits where our finals hold K bits / K channels (5.93: MLP 2.83 vs 2.52, K 2.00 vs 2.16 bits,
        K kept 80 vs 94) -- 293's 128K price. -> coverage is not the problem; ranking is.
    (b) Cheap rankings, checked before any GPU run:
        - reference-set GP (312): fails at 16K.
        - the calibrated correction (labset.Corrected, gated, 209) is already a seed-1 candidate at every budget and missed them.
        - the W <-> KV price path (memory is affine in L, m_L = c + W + L KV, so at fixed memory the length changes only the
          weight / KV exchange rate; candidates = minimisers of objective - nu * weight bits over the box for all nu >= 0, i.e. the
          lower convex hull of objective vs weight bits): 1-14 configs per box (Llama 128K 4-7), and it holds a closing config at
          only 2 of the 7 gap budgets (128K 6.75, 7.16) -> not pursued (price_path.py, scratchpad).
        - the stage-1 10% band holds most closing configs but is 27-76 configs per box; at ~13 GPU-h per RULER@128K config that
          is 350-1000 GPU-h per model-length -- not a cheap selection.
    (c) COMPLETE gap test (10-24 02:40, all 13 tasks): a similar archive config is within the detectable difference of the best
        at 6 / 7 budgets (128K: 5.93 #0 43.5 vs 45.9, -2.4 / MDD 3.9, +9.1 over our final; 6.34 #3 -3.9 / 4.8; 6.75 #4 -1.7 / 3.4;
        7.16 #6 -2.0 / 2.9) -> pre-registered branch = selection, as (a). Our FINAL vs the best, paired: 64K 5.03 -5.5 (MDD 4.8),
        5.30 -4.4 (3.9), 5.58 -2.2 (3.4); 128K 5.93 -11.5 (4.4), 6.34 -3.9 (4.2), 6.75 -3.2 (3.7), 7.16 -2.8 (3.2) -> the gap
        exceeds the detectable difference at only THREE budgets (64K 5.03 / 5.30, 128K 5.93); at the other four our final is
        already within noise of a best that is itself the max of 5-7 configs (biased upward).
    Conclusion: at Llama 64K / 128K low-mid budgets the 4K objective's KV-vs-weight price is wrong (293; in-box pair order 0.55,
    296) and only labels at that length identify the better configs, which the archive already holds. Reported as a LIMITATION;
    no week-1 fix; the method is frozen as of 2026-10-24 (stage 1 split + 4-bit reference, 4-D stage 2 50 x 200, selection =
    the current finals' rule: objective pick, calibrated pick and split-grid pick, one RULER seed). The 128K gap test still
    completes for the record (cwe / fwe / qa).

312. P2 -- D2 CLOSED: A ONE-TIME REFERENCE SET DOES NOT REPLACE PER-BUDGET SELECTION (2026-10-24; user: "one time for measuring
    and analyzing over each benchmarks with small set of reference mixed precision configs ... before final selecting").
    Purpose: cut selection to a fixed 24 RULER runs per length, reused at every budget. Test (refset_eval.py select): a GP fitted
    on the 24 reference configs (300) at L (prior mean linear in -log objective and log memory, SE residual over log objective,
    log memory, attention / MLP W bits, K / V bits, K / V kept), pick = highest prediction among ALL stage-2 archive configs in
    each budget box (+-0.5%), vs the current final, RULER@L seed 0 paired (runs finished when the rule failed):
      Llama 16K  4.17 14.1 vs 45.6 -31.5* (pick objective rank 109 / 156), 4.71 -2.3* (rank 2), 5.07 -1.3* (rank 3); 4.35 -1.4,
                 4.53 -0.3, 4.89 +0.2, 5.25 -0.6, 5.42 +0.3, 5.60 +0.2 n.s.; mid 4.80 +0.6; 32K 5.44 -0.7
      Qwen  16K  4.39 +1.5, 4.75 +0.8 n.s.; mid 5.39 +0.1; 32K 4.20 -2.2, 5.52 -0.4 n.s.   (1 / 10 and 1 / 9 picks = the final)
    Pre-fixed rule (no budget significantly worse in either model, >= 1 better) -> FAILS (Llama 3 worse / 0 better) -> not
    adopted; the 27 remaining refpick runs and the held 64K / 128K reference arrays were cancelled.
    Why (tokens, parts): at 4.17 the pick is attention 3.33 / MLP 2.00 / K 2.00 bits / V 2.00 / K kept 74 / V kept 64.5 vs the
    final 2.76 / 2.03 / 2.38 / 2.00 / 101 / 75.5 -- the attention premium the references carry (188) was extrapolated into a
    K-starved corner outside their support (predicted 52.4, measured 14.1; wrong 325 / 205, truncated 131 / 41, repetition
    34 / 14; single-needle copies with corrupted digits, ': 699.' for 6992010, 6205909 for 6205929 = K precision damage;
    niah_single_2 10 / 88), against an objective that ranked it 109th. At 4.71 / 5.07 the picks sit at objective rank 2-3 and
    differ only in attention vs MLP; the losses are cwe (19 / 41, 50 / 65) and vt (77 / 90) -- 1-3 point within-budget
    differences that 24 configs spread over 4.2-6.0 GiB cannot resolve: a range-wide reference set learns the across-budget
    trend (the 302 problem), not the within-budget order selection needs.
    Consequence: selection stays the current rule (objective picks + one RULER seed in the box, 297). The open P2 item is the
    Llama long-context gap test (gapnear @128K, 306).

311. P1 -- D3 CLOSED: NO K / V SPLIT (2026-10-23; user: "analyzing splitting kbits vbits kdim vdim would be the first step").
    Equal-memory moves around the current finals at 16K (kv_share_mk.py KVSPLIT=1), RULER seed 0 paired vs base, pooled over
    5 budgets, with the stage-2 objective change:
      Llama  k->v -1.1*, vdim->kdim -1.5*, kbits->kdim -1.8*, vdim->vbits -1.5* (all also loss-worse); kdim->vdim +0.62
             [+0.02, +1.24] with loss +2.6% (the only sign disagreement, borderline); v->k / vbits->vdim / kdim->kbits ~0
      Qwen   k->v -2.3* (4.03: -11.5*), kbits->kdim -3.1* (4.03: -11.9*), vdim->kdim -0.8* (all loss-worse); kdim->vdim +0.31
             [-0.34, +0.98] n.s.; the rest ~0
    Pre-fixed rule (an exchange is mispriced if RULER gains with CI > 0 while the loss calls it worse, in BOTH models at 16K) ->
    none; the loss prices every K / V exchange in the right direction (it misjudges magnitudes: per unit of loss V channels
    are worth more on RULER than K bits for Llama) -> KV stays ONE stage-1 axis; the held 64K arrays were cancelled.
    With D1 (310) also closed, the stage-1 design is unchanged: attention / MLP / KV searches, 4-bit reference.

310. P1 -- D1 CLOSED: THE FP16 REFERENCE IN STAGE 1 IS NOT ADOPTED (2026-10-23). Llama all-axes FP16 reference with the joint-scale
    band (moo4_gbg16abs, 50 x 200), objective-only picks vs the current arm's, RULER@16K seed 0, 19 budgets: better 1 (mid 4.98
    +1.4*), WORSE 8: 4.17 -15.4* (wrong 268 / 205, truncated 89 / 41, repetition 46 / 14), 4.35 -9.3*, mid 4.26 -13.3*, mid 4.62
    -6.2*, and -1.3..-2.1* at 4.89 / 5.42 / 5.78 / mid 5.69. At the low budgets the two picks have the SAME held-out objective
    (4.17: 1.554 vs 1.552; 4.35: 1.159 vs 1.162; mid 4.26: 1.311 vs 1.337) but the FP16-reference pick carries less attention
    (2.54 vs 2.76, 2.58 vs 2.69, 2.60 vs 2.80 bits) and more KV channels (K kept 0.96 vs 0.83 at 4.35) -- the same trade as Qwen's
    one loss (309). With the reference unquantized, KV error becomes visible to the loss and the loss-optimal set shifts toward
    KV-heavy, attention-light allocations; at equal loss RULER prefers attention (188), so the picks lose. Pre-fixed rule: not
    better-or-similar in either model (Qwen 4 better / 1 worse, Llama 1 / 8) -> the 4-bit-reference stage 1 stays; no Qwen rerun.
    What transfers from MCKP's FP16 advantage (307) is the diagnosis (a quantized reference hides K precision), not the remedy:
    inside our pipeline the hidden quantity that matters most is attention, which the loss under-prices with either reference.

309. P1 -- QWEN FP16-REFERENCE ARM (relative band), STEP 1: 4 BETTER / 1 WORSE -> RULE NOT MET (2026-10-23). Objective-only picks
    (held-out gov) of moo4_gbg16 vs the current arm's objective-only picks, RULER@16K seed 0, 17 budgets (ruler_budget_table.py
    --proxyarm moo4_gbg16 --tokens): better 4.03 +3.5* (wrong 69 / 75, truncated 56 / 67, margin 7.00 / 5.40), 4.75 +1.8*,
    mid 4.30 +3.2*, mid 5.21 +1.3*; WORSE mid 4.12 -5.0* (68.0 vs 73.0; wrong 109 / 67); 12 ties within +-1.5. At 4.12 the FP16
    reference makes the KV loss visible and the lowest-loss config buys K (3.32 vs 3.07 bits, 92% vs 81% kept) with attention
    (2.50 vs 2.71) -- the objective prefers it (held-out 1.099 vs 1.119), RULER does not (the attention mispricing, 188). The
    FP16 reference improves the candidates (more significant wins than losses), but objective-only selection can trade attention
    away at low budgets. Decision per rule: not adopted on Qwen's relative-band run; the Llama all-axes arm with the joint-scale
    band (moo4_gbg16abs, round 107) is judged next; if it passes, Qwen reruns with the same band before D1 is closed.

308. P1 -- FP16 REFERENCE FOR ALL STAGE-1 AXES NEEDS A BAND ON THE JOINT-LOSS SCALE (2026-10-23; user: "why do we only use fp16 for
    kv in llama? why don't you use them for all axis?"). The Llama FP16-reference attention search DID measure high-bit configs
    (attention 3.5-3.75 / 3.75-3.9 / 3.9-4.0 bits: 100 / 20 / 18 of 3,820), but the relative 10% band kept 29 / 0 / 0: with the
    other parts unquantized the component loss near 4 bits is tiny, so "within 10% of the front" becomes far stricter than in the
    4-bit-background sets (149 / 7 / 1 kept). The band only stands for "close enough to matter after composition", which is a
    joint-loss tolerance -> keep l <= front_FP16(c) + 0.10 x front_4bit(c) (the same absolute tolerance the 4-bit sets use at that
    cost; scratchpad band_abs.py -> rescored/2610230100_<m>_<ax>_gbg16abs). Nearest member to MCKP's attention at Llama 16K 5.42 /
    128K 7.16 GiB: 0.18 / 0.08 bit per linear (4-bit sets 0.17 / 0.08; relative-band FP16 set 0.31 / none); KV stays as close as
    the FP16 KV set (K bits 0.09-0.22). Decision: Llama runs the FP16 reference on ALL axes with this band (moo4_gbg16abs, seed
    jobs 1228904-07; replaces the KV-only moo4_kv16, cancelled before it started); Qwen's relative-band FP16 arm (moo4_gbg16, round
    180) is judged first, then rerun with the same band if the method is adopted (one procedure for every model).

307. [ATTRIBUTION CORRECTED by 316: reference AND scoring window differ between the two runs] P1 -- WHY THE FP16-REFERENCE KNAPSACK BEATS THE 4-BIT-REFERENCE ONE (2026-10-23; user: "what is the real reason?"; scratchpad
    mckp_ref_why.py; same converged solver, same budgets, RULER@16K seed 0). The 4-bit-reference knapsack is BLIND TO K PRECISION:
    from the all-4-bit model, cutting one layer's K barely moves the loss (masked by the existing weight / KV error and below the
    document noise floor, 292), so the DP prices K as nearly free, keeps K at ~2.1-2.8 bits at every budget and, with no visible
    value left to buy, stops using memory -- Llama's pick is IDENTICAL at 5.25 / 5.42 / 5.60 / 5.78 GiB (attention 3.18, MLP 3.47,
    K 2.47, V 2.06 bits), Qwen's at 5.12-5.66. From FP16 the K / attention marginals are visible and the DP buys K first:
      mean allocation change FP16 - 4-bit ref   Llama attention +0.45, MLP -0.15, K +1.09, V +0.21 bits, K kept +0.20, V kept +0.26
                                                Qwen  attention +0.54, MLP +0.03, K +1.17, V +0.86 bits, K kept +0.17, V kept +0.23
      RULER 4-bit -> FP16 ref: Llama 18.4->35.0 (4.17), 62.8->70.5 (4.53), 84.4->92.9 (5.25), 84.4->93.8 (5.60);
                               Qwen 67.7->75.8 (4.03), 73.8->81.6 (4.21), 83.3->89.8 (4.75), 86.1->91.2 (5.48)
      gains by task (mean over budgets): Llama cwe +31.6, vt +19.8, multikey_3 +16.6, fwe +14.6, multikey_2 +11.8, multivalue +10.6;
                                         Qwen  cwe +16.4, multikey_3 +12.8, vt +10.3, multikey_2 +6.4 -- the key-precision tasks
      failures 4-bit -> FP16 ref: Llama 5.25 wrong 55->26, partial 114->73; 4.17 truncated 185->68, repetition 57->27;
                                  Qwen 4.21 wrong 88->44; 4.75 partial 127->73
    -> the reference decides what the marginals can SEE. Under a quantized reference the loss is already saturated, so K (and
    attention) precision looks worthless and the allocation starves exactly the parts long-context retrieval needs. Our stage-1
    KV search has the same blindness when run with 4-bit weights (299: KV loss flat above eff ~3 bits); the FP16-background KV
    set (gbg16 / kv16 arms, running) is the matching fix in our pipeline.

306. [CORRECTED, see the end] P1 -- THE ONE REMAINING LARGE GAP AT LLAMA LONG CONTEXT (2026-10-23; user: "why suddenly MCKP? where is
    the gap?", "we've been stuck here for a year"). Goal-aligned readout (scratchpad regret_best.py): regret = best measured RULER
    among ALL configs that fit the budget (any arm / baseline) - our final. Qwen <= 2.7 everywhere; Llama <= 2.2 except long
    context low / mid budgets: 64K 5.03 5.5, 5.30 4.4, 5.58 2.2; 128K 5.93 11.5, 6.34 3.9, 6.75 3.2, 7.16 2.8 (16K 4.35 4.1).
    At ALL seven long-context budgets the best config is absent from the current stage-2 archive (moo4_sm; our final ranks 1-12
    on the objective in its box) and differs the same way (best vs final, attention / MLP / K bits / K kept):
      64K 5.03 3.16/2.41/2.03/0.67 vs 2.80/2.41/2.22/0.76   128K 5.93 3.73/2.84/2.00/0.60 vs 3.64/2.52/2.16/0.73
      128K 6.34 3.81/3.10/2.03/0.67 vs 3.64/2.85/2.34/0.79  128K 7.16 3.87/3.50/2.72/0.82 vs 3.43/3.53/2.81/0.84
    -> more attention (and MLP) bits, less K at long context: the direction the loss mis-prices (188, 293). The best configs come
    from MCKP and from earlier covering / entropy stage-2 arms (cov3, ts3_ent), i.e. from searches that spread evaluations over
    the cost space instead of concentrating them at loss-best splits (core point 4: moo4 spends 71-76% in attention-light splits).
    CORRECTION (same day; user: "best configs might not be exactly in but there would be similar ones"): exact-match was the wrong
    test. Nearest archive configs in the same box (scratchpad gap_near.py; distance = max over attention / MLP / K / V bits in
    0.5-bit units and K / V kept in 10% units): 6-60 configs within one unit of the best at every gap budget; the nearest is
    CLOSER to the best than our final in aggregate (0.20-0.76 vs 0.56-1.29) with similar per-layer distance, but the loss ranks it
    low (rank 4, 58-99, 14-38, 80, 19, 27, 1 of 221-381 in the box) -> mostly a SHORTLIST / selection problem (cf. 297: configs
    the loss ranks low never reach the top-K), except 64K 5.03 / 128K 6.34 where the nearest is ~0.75 away. To confirm that the
    similar configs actually score like the best: RULER seed 0 on the 2 nearest unmeasured per budget (14 configs, gapnear_s0,
    2610230000_<m>_*_t{65536,131072}_gapnear). Rule: if they land within the detectable difference of the best at >= 4 of 7
    budgets, the week-1 fix is selection (benchmark-aware ranking of the whole box at that length), not a new search.

305. P1 -- THE CORE GAP IS STAGE-1 COVERAGE OF THE ALLOCATIONS MCKP WINS WITH (2026-10-22; user: "are you understanding the goal,
    purpose of this project? it seems you prefer do easy things"). Where MCKP (FP16 reference) beats our final (Llama 16K 5.25 /
    5.42, 128K 5.93 / 6.75 / 7.16; Qwen 16K 4.75), the nearest stage-1 member to each MCKP component at the same cost (+-3%),
    mean per-layer distance (scratchpad cover_mckp.py), current 4-bit sets | gov-FP16 sets:
      Llama 16K 5.42  attention 0.17 (16 members) | 0.31 (2)   MLP 0.24 | 0.29   KV: K bits 0.28 | 0.09, V bits 0.53 | 0.31
      Llama 128K 7.16 attention 0.08 (7) | none (0)            MLP 0.24 | 0.33   KV: K bits 0.28 | 0.19, V bits 0 | 0
      Qwen 16K 4.75   attention 0.15 | 0.15                    MLP 0.10 | 0.17   KV: K bits 0.32 | 0.14, V bits 0.46 | 0.36
    -> neither stage-1 set contains MCKP's per-layer allocation (0.1-0.5 bit per layer away), so the stage-2 product cannot
    represent it -- the miss is structural, not a search-effort problem. The FP16 background brings the KV set much closer
    (K-first / V-low, 299) but makes the W sets WORSE at high bits: under FP16 the attention / MLP loss near 4 bits is tiny,
    so the relative 10% band keeps almost no high-bit members (Llama attention near 3.8-3.9 bits: 2 and 0 members vs 16 and 7).
    Decision: the held Llama gov-FP16 stage 2 (which would lack exactly the high-attention allocations where Llama loses) is
    replaced by the arm with the best measured coverage of every component: KV set from the FP16 background + attention / MLP
    sets from the current 4-bit searches (moo4_kv16; seed jobs 1227332-35; same 50 x 200, same judge). Open: the band rule itself
    (relative 10%) is a hand-set constant that breaks where the loss is small -- to be replaced by a band derived from the
    objective's document-level uncertainty.

304. P1 -- THE WIKITEXT-FP16 STAGE-1 ARM FAILS END TO END (2026-10-22; user: "keep on wikitext fp16 search"). All stage-1 searches
    on wikitext with the other targets at FP16, stage 2 moo4 50 x 200 on the wikitext objective, objective-only picks on HELD-OUT
    wikitext windows (17-32 of n_sample 1536), RULER@16K seed 0, vs the current arm's objective-only picks (same rule):
      Qwen  4.03 54.6 vs 68.2 (-13.6*)  4.21 -2.9*  4.39 -1.9  4.57 -2.6*  4.75 +0.3  4.93 -0.1 | mid 4.12 -18.1*  4.30 -0.9  4.48 -3.8*
            4.66 -0.4  4.84 -0.9  5.02 +0.0
      Llama 4.17 17.9 vs 45.6 (-27.7*), other budgets cancelled once the rule was decided
    -> pre-fixed rule (no budget significantly worse than the current objective-only pick, >= 1 better) FAILS in both models;
    the losses sit at the low budgets, where a short-window wikitext objective cannot see long-context retrieval damage (cf.
    298 / 301: wikitext fronts worse on held-out gov and on narrativeqa). The remaining RULER runs were cancelled; the gov stage-1
    corpus stays. The gov-FP16 arm (moo4_gbg16, Qwen running) is judged the same way.
    TOKEN-LEVEL CHECK (user: "seems like a bug? ... don't analyze mean accuracy alone, see generated tokens, logits"): no pipeline
    bug -- same measurement config (AWQ table, KIVI + ThinK, sink 8, rotation), memory matched (Qwen 4.025: 4.042 vs 4.039 GiB),
    'current pick' = the current arm's config chosen by the SAME rule (lowest held-out objective in the box; not the final).
    The wikitext configs move memory away from what long-context copying needs: Qwen 4.025 V kept 64% vs 76% and more 2-bit K
    layers; 4.207 attention 2.78 vs 3.39 bits; 4.570 K / V bits 3.14 / 2.36 vs 3.71 / 3.39 (MLP 2.85 vs 2.75); Llama 4.168
    attention 2.46 vs 2.76, V kept 55% vs 59%. The failures are copy corruption and wrong-key retrieval, with lower confidence:
      Qwen 4.03 failures new / cur: wrong 114 / 75, truncated 84 / 67, repetition 15 / 1; mean top1-top2 margin 5.07 / 5.40
      Llama 4.17: wrong 277 / 205, truncated 152 / 41, repetition 88 / 14; margin 2.88 / 3.41
      examples (ref -> new / cur): 3087819 -> 30878119 / 3087819; 6299778 -> 629778 / 6299778; uuid ...4e17... -> ...4e11...;
      1a32e148-... -> 1a32e1148-...; Llama 6992010 -> 6991 / 6992010; multikey: 6745753 -> 9944460 (another key's value).
    Mechanism: a 2K-window objective barely sees KV-cache / attention errors (the cache is short), so it buys MLP bits with them;
    at long context those errors show up as digit-level copy errors and key confusion. The judge now prints these token-level
    stats by default for every compared pair (ruler_budget_table.py --proxyarm <arm> --tokens).

303. P2 -- WHAT ONE RULER SEED CAN DETECT (2026-10-22; user: "how can we improve with a mathematical / theoretical way?" -- not
    another additivity test). RULER@L seed 0 = 650 Bernoulli outcomes (13 tasks x 50); for a paired comparison the variance comes
    only from the examples where the two configs disagree, so the minimum detectable difference (80% power, alpha 0.05) is
    MDD = 2.8 sd(d) / sqrt(650). Final vs MCKP at every budget (scratchpad mdd.py):
      Llama  MDD median 2.7 pts (0.8-4.8); disagreement 6-40%, highest at low budgets; observed |diff| < MDD at 29 / 40 budgets
      Qwen   MDD median 3.2 pts (1.4-4.4); observed |diff| < MDD at 33 / 37 budgets
    -> with one seed, two near-front configs at a mid / high budget are distinguishable only if they differ by ~2-4 points; most
    of the 1-2 point effects we have been chasing (selection steps, part moves at high budgets, arm comparisons) are below what the
    test can see. Sample size for a 1-point paired difference at a typical mid budget (MDD 2): n ~ 650 x (2 / 1)^2 ~ 2,600 examples
    -> more examples per task in ONE run, not more seeds; and a pre-registered tie rule: |diff| < MDD = tie, choose the cheaper /
    simpler config. Use: (a) power-check every planned comparison before submitting (expected effect vs MDD); (b) report MDD next to
    every per-budget difference; (c) for the remaining winner's-curse bias of picking the best of K noisy candidates, apply the
    selection-adjusted interval (Andrews, Kitagawa, McCloskey, "Inference on winners").

302. [DEMOTED same day -- entire-range regression, see the LOCAL note at the end] P2 -- WHAT RULER PAYS FOR, PART BY PART, BEYOND THE LOSS (2026-10-22; user: "analyze the impact of kbits vbits kdim vdim attn
    mlp over benchmarks"; cpu_jobs/actquant_twin/refset_eval.py parts). Every RULER-labelled config (seed 0, 13 tasks) with a
    known stage-2 objective (labelled panel pool + stage-2 archive incl. finals and the reference set): Llama 433 / 101 / 153 / 140,
    Qwen 341 / 87 / 131 / 112 configs at 16 / 32 / 64 / 128K. logit(RULER) ~ log loss + attention / MLP / K / V bits + K / V kept
    channels, bootstrap over configs. Effect AT FIXED LOSS in RULER points at RULER 80 per +1 bit or +10% kept (* CI excludes 0):
                      attention     MLP          K bits        V bits        K kept        V kept
      Llama  16K      +7.6*         +8.2*        -2.4          -7.6*         +4.1*         +3.1*
             32K      +8.7*         +4.0         -6.4*         -5.6*         +4.0          +4.7*
             64K      +11.8*        +3.2         -8.9*         -3.6*         +6.7*         +2.5
             128K     +10.3*        +8.6*        -11.6*        +2.0          +1.0          -0.1
      Qwen   16K      +4.6*         -2.1         -0.2          -0.9          -0.7          +0.8
             32K      +3.3*         -1.7         -4.3*         +0.5          +3.4*         -1.5
             64K      +3.0*         +0.4         -1.4          -3.2*         +1.5*         +0.4
             128K     +2.0*         -5.0*        -4.1*         -1.3          -0.3          -2.4*
    LOO R^2 of logit RULER, loss alone -> loss + 6 parts: Llama 0.84->0.91, 0.72->0.82, 0.77->0.88, 0.67->0.82; Qwen 0.84->0.89,
    0.91->0.93, 0.93->0.95, 0.89->0.96 (the parts add +0.02..+0.15 everywhere). A positive effect at fixed loss = RULER values the
    part MORE than the loss does; negative = the loss over-credits it.
    -> (1) attention: under-priced by the loss in all 8 cells (per GiB attention > MLP in 8/8) -- the known core point (188).
    (2) K bits: over-credited by the loss (negative at fixed loss) in 6/8 cells, significant at 32K-128K in both models and growing
    with length in Llama (-2.4 -> -11.6) -- matches 293 (the finals over-spend on K at 128K; MCKP with less K wins there).
    (3) K kept channels vs K bits: priced differently per GiB at 4/4 lengths in Llama and 2/4 in Qwen (RULER prefers channels over
    bits relative to the loss) -- the only KV sub-part exchange that meets rule (b) in BOTH models; V bits vs V kept: Llama 2/4,
    Qwen 0/4 (opposite at 128K) -> no. K bits vs V bits: inconsistent sign.
    (4) per task group: attention helps retrieval most (single / multi-key / multi-value, up to +27.7 at Llama 64K); the negative
    K-bits effect is largest on variable tracking and aggregation at long context; Qwen MLP is strongly negative on multi-value
    retrieval at fixed loss (-22.6* / -32.8* / -21.2* at 16 / 32 / 128K: the loss over-credits Qwen MLP there).
    Caveat: observational (configs come from searches and selections), parts are collinear (max |r| 0.94-0.98); the designed
    equal-memory moves (kv_share_mk.py KVSPLIT=1, RULER pending) test (2)-(3) directly: kbits->kdim is the move whose loss penalty
    (+2..+16%) the observational model says RULER does not share. If RULER confirms it at >= 2 of 3 lengths in both models, K kept
    channels become their own cost axis (split K bits / K channels) like attention / MLP.
    LOCAL NOTE (user: "why rely on such correlation? ... entire range correlation"): the table above pools configs over the whole
    memory range (Llama 4.2-9.3 GiB, RULER 3-94), where the parts move together with the memory level and with each other (K / V
    parts r 0.94-0.99 over the whole stage-2 archive: the KV eps-set ties them), so 'at fixed loss' coefficients are confounded and
    are not the question selection asks (which allocation wins AT a budget). Re-fit WITHIN iso-memory windows (+-1% at L, window
    fixed effects, bootstrap over windows; LOCAL=1 refset_eval.py parts): attention stays positive in 6/8 cells (sig Llama 16/32/
    64K, Qwen 16/64K); K bits Llama -4.5* / -2.4 / -0.2 / -2.5 (the growth with length is gone); K kept vs K bits is priced
    differently only at Llama 32K and the OPPOSITE way at Qwen 16K -> (2)-(3) do not survive locally. Evidence for the K / V parts
    = the designed equal-memory moves only (kvsplit RULER 16 / 64 / 128K + LongBench-E + HELMET@16K at 3 budgets; refw attention
    <-> MLP and W <-> KV moves the same; paired per budget and per task vs the base, with the loss change). The reference set's
    LongBench-E / HELMET runs (meant for the global analysis) were cancelled; its RULER stays for the selection test (300) at
    lower priority.

301. P1 -- FOUR STAGE-1 ARMS, W FRONTS ON THREE HELD-OUT YARDSTICKS (2026-10-22; scratchpad fr_eval4.py; frcmp + frcmp16; all
    fronts re-measured with the common 4-bit background; gap vs the current gov 4-bit fronts, attainment over the common cost
    range, paired bootstrap over documents; * = CI excludes 0):
                       held-out gov            held-out wikitext       narrativeqa (neutral)
      Llama attention  gov16 -3.0 [-6.4,+0.1]  gov16 -2.2*  wt216 -2.3   gov16 -3.2*  wt216 -2.8     wt2 4-bit +16.9* / wt216 +9.7* on gov
            MLP        gov16 -0.1              gov16 -3.5*  wt216 -4.5*  gov16 +1.6   wt216 +6.0*    wt2 4-bit +6.2* / wt216 +7.8* on gov
      Qwen  attention  gov16 -1.7*             gov16 -0.4   wt216 -3.8*  gov16 +2.6*  wt216 +0.2     wt2 4-bit +7.7* / wt216 +11.0* on gov
            MLP        gov16 -0.4              gov16 -0.2   wt216 -0.5   gov16 +0.1   wt216 +4.6*    wt2 4-bit +5.0* / wt216 +6.7* on gov
    -> (a) wikitext calibration, with either background, is worse on held-out gov in all 4 cells and worse on the neutral corpus
    for MLP in both models: gov stays (298 holds for the FP16 arm too). (b) The FP16 background does not change the W fronts by the
    pre-fixed rule (better on held-out gov with CI < 0 AND not worse on narrativeqa): Llama attention is the closest (-3.0 / -2.2* /
    -3.2*, gov CI touches 0), Qwen attention is better on gov but worse on narrativeqa, MLP is a tie in both models. The background
    matters for the KV front (299: the 4-bit-W floor above eff ~3), which a 4-bit-background yardstick cannot show -> the gov-FP16
    and wikitext-FP16 arms are judged end-to-end (stage 2 moo4_gbg16 / moo4_wt2bg16, running) by RULER per budget vs the current
    final and MCKP.

300. P2 -- A ONE-TIME BENCHMARK REFERENCE SET (user 2026-10-22: "measure and analyze each benchmark once on a small set of
    reference mixed-precision configs before the final selection, one time for all memory / lengths"). Offline (scratchpad
    refset_sim.py) on the RULER-labelled panel pool (finding 297's data; seed 1 revealed, seed 0 judges, boxes = benchmark
    budgets +-2%): N references per length chosen ONCE, benchmark-agnostic (maximin over standardised log loss / log memory /
    attention, MLP, K, V bits / K, V kept), GP on their scores (prior linear in -log loss, log memory), pick = highest posterior
    mean in EVERY box, no per-budget run. Mean seed-0 regret per length (RULER points) 16K / 32K / 64K / 128K [runs per length]:
      Llama  loss pick 2.82 / 1.51 / 3.49 / 3.56 [0]   2 runs/budget 1.80 / 1.16 / 2.40 / 3.81 [20]   3 runs/budget 1.00 / 0.68 / 1.58 / 3.14 [30]
             REF-12  4.70 / 1.22 / 0.94 / 3.21   REF-24 1.65 / 1.16 / 0.85 / 1.35   REF-24 over 10 design starts: mean 1.59 / 0.82 / 1.18 / 1.75, worst 3.43 / 1.28 / 2.66 / 2.77
             random 24 references 2.61 / 1.07 / 2.71 / 2.99
      Qwen   loss pick 1.95 / 1.45 / 1.67 / 1.52      2 runs/budget 1.06 / 1.07 / 1.35 / 1.88        3 runs/budget 1.06 / 0.82 / 1.24 / 1.06
             REF-12  0.49 / 1.19 / 2.06 / 1.51   REF-24 0.60 / 0.81 / 1.04 / 1.32   REF-24 over 10 starts: mean 1.18 / 0.95 / 1.45 / 1.32, worst 1.71 / 1.22 / 1.83 / 1.44
             random 24 references 1.86 / 1.30 / 1.77 / 1.37
      Other lengths only (no reference at the target length, log length as a feature): N=12 per length Llama 1.35 / 1.02 / 1.72 / 2.80,
      Qwen 1.65 / 1.08 / 1.41 / 1.08 (all below the loss pick); N=24 Llama 128K 3.85 (above the loss pick 3.56).
    Pre-fixed rule (REF-12 <= loss pick at every length and <= 2 runs/budget at >= 3 of 4, both models) NOT met at N=12 (Llama
    16K 4.70, Qwen 64K 2.06). At N=24 the design-averaged regret is below the loss pick at every length in both models and about
    equal to 2 benchmark runs per budget, with the largest gain where the loss is weakest (Llama 64K 1.18 vs 3.49, 128K 1.75 vs
    3.56); design beats random references (7/8 cells); the worst design start can still lose to the loss pick at one length.
    The cost does not grow with the number of budgets (24 runs per length serve any memory). Length transfer is unreliable at the
    128K endpoint (cf. 296) -> the reference set must be measured at each length the benchmark covers (at least the endpoints).
    -> Not a replacement of the per-budget run yet; the real test uses the designed reference set now being measured: the
    current finals at 16K (5 budgets) / 64K / 128K (3 each) + equal-memory moves along EVERY exchange (K/V parts from 299, plus
    kv->w, w->kv, attn->mlp, mlp->attn: kv_share_mk.py KVSPLIT=1 MOVESET=w -> 2610220100_<m>_*_refw, loss 2610220100_<m>_refw_loss,
    RULER JN refw_s0). The same labels give the per-length price table (the 'analysis' of the benchmark) and the reference model.
    PRE-FIXED RULE for the real test: fit on the reference set only, pick in the full stage-2 archive box (+-0.5%) at every budget
    of that length, RULER seed 0 on picks that differ from the current final; adopt as the selection step iff no budget is
    significantly worse than the current final in either model and at least one is significantly better.
    REDESIGN (same day; user: "this phase does not consider length, just search objectives, then run the benchmark with lengths
    or memory", "this phase should analyze the effect of each search objective with benchmarks"): the length-specific move set
    (refw) was CANCELLED. Reference set = ONE set per model chosen only in the stage-2 objective space (pricing_match.py MODE=refset):
    archive configs near the front (loss within 10% of the best config costing <= 1/8 bit more on every axis) and inside the
    finals' loss range (Llama <= 1.595, Qwen <= 1.436; beyond it RULER is at its floor), then a D-optimal design for the quadratic
    model in (log loss, attention W bits, MLP W bits, KV effective bits): 24 configs, objective correlation in the design <= 0.62
    (band 0.72). The SAME configs run RULER seed 0 at 16K / 32K / 64K / 128K (JN refs_s0, 2610220200_<m>_*_t<L>_refset) and
    LongBench-E once (refs_lbe). Analysis: refset_eval.py -- per model x benchmark length: LOO R^2 of loss only / loss + memory /
    loss + the three costs; each objective's effect (per bit at fixed loss, per GiB at that length).
    PRE-FIXED READING: (a) the loss alone is enough for a benchmark at a length if the three costs add < 0.05 LOO R^2; (b) a cost
    objective must stay a separate search axis if its effect per GiB at fixed loss differs from another part's (CI excludes 0)
    at >= 2 of the 4 lengths in each model; parts that never differ can be merged (fewer search dimensions); (c) the fitted
    per-length model is then the selection test above (picks in the full archive box vs the current final, RULER seed 0).

299. P1 -- UNDER THE 4-BIT BACKGROUND THE KV LOSS FLATTENS ABOVE EFF ~3 BITS, SO THE KV FRONT CANNOT SEE THE ALLOCATION THE
    FP16-REFERENCE KNAPSACK WINS WITH (2026-10-22; user: "can splitting all axes (attn, mlp, kbits, vbits, kdim, vdim) solve the
    existing problems or select better configs?"). Stage-1 KV fronts (loss vs eff KV bits), best loss per eff bin 2.5 / 3.0 / 3.5 / 4.0:
      Llama 4-bit background (current, margin)  0.256 / 0.244 / -     / -       FP16 background (smargin)  0.160 / 0.109 / 0.092 / 0.089
      Qwen  4-bit background (smargin)          0.330 / 0.297 / 0.292 / 0.288   FP16 background (smargin)  0.181 / 0.126 / 0.104 / 0.100
    With 4-bit weights the KV loss drops only 3-13% from eff 2.5 to 4 (the weight error dominates); with FP16 weights it halves.
    Front members above eff 3: Llama 12 vs 69. Allocation at eff 3.0-3.5 (K bits / V bits / K kept / V kept):
      Llama 4-bit bg 3.45 / 2.87 / 96% / 90%   FP16 bg 3.67 / 2.55 / 99% / 93%
      Qwen  4-bit bg 3.36 / 2.80 / 94% / 89%   FP16 bg 3.62 / 2.57 / 97% / 92%
    -> with a visible signal the front buys K first (bits and channels) and keeps V near 2 bits: the allocation the FP16-reference
    MCKP picks (Llama 16K 5.25 GiB: MCKP K 3.72 / V 2.28 / K kept 100% vs our final K 3.66 / V 2.91 / 98%; MCKP better there).
    The within-KV allocation is reachable with ONE KV axis once the stage-1 loss can see it; the missing piece is the reference,
    not more axes. Actions: (1) the gov-FP16 arm (all stage-1 searches with the other targets at FP16, gov smargin, per-axis windows)
    goes end-to-end: band-10% sets -> 520 seed -> moo4_gbg16 (Qwen started 10-22 00:47; Llama after its KV search 1214202).
    (2) Before any extra axis, the attention / MLP pricing test (188) on the four KV parts (user: "analyzing splitting kbits vbits
    kdim vdim would be the first step"): kv_share_mk.py KVSPLIT=1 -> equal-memory moves v->k, k->v, vdim->kdim, kdim->vdim,
    kbits->kdim, kdim->kbits, vbits->vdim, vdim->vbits around the current final at 16K (5 budgets) / 64K / 128K (3 budgets each),
    RULER seed 0 + the stage-2 objective on bases and variants (2610220100_<m>_*_kvsplit, cpu_jobs/actquant_twin/kvsplit_eval.py).
    PRE-FIXED RULE: a KV part gets its own axis only if one direction gains RULER (pooled CI > 0) at >= 2 of 3 lengths in EACH model
    while the objective calls the move worse; a gain the objective also sees is a search miss (fix the search, not the axes).
    Grid: no longer a baseline (user 10-22); baselines = MCKP (FP16 reference) and the previous final.

298. P1 -- WIKITEXT AS THE STAGE-1 CALIBRATION SET: THE SEARCHED FRONTS ARE 5-17% WORSE ON HELD-OUT LONG DOCUMENTS (2026-10-21;
    user: "do we need long gov report rather than short wikitext once attention / MLP are split?", "you can run wikitext search").
    Same budget, window, smargin and 4-bit background; only the calibration set differs (gov_report 8 x 8K vs wikitext 4 x 2K
    stitched lines). Every front member of both searches re-measured on HELD-OUT gov documents 8-15 (neither search saw them);
    attainment gap at matched cost, wikitext vs gov, paired bootstrap over documents:
      Llama attention +16.9% [+10.6, +24.0]   MLP +6.2% [+4.2, +9.1]     Qwen attention +7.7% [+5.4, +10.3]   MLP +5.0% [+3.5, +6.8]
    worst for Llama attention at low cost (+20%). -> pre-fixed rule: wikitext is NOT an equivalent stage-1 loss; gov stays.
    Caveat: the yardstick is a long gov corpus (held-out documents, but the gov arm's corpus); the size of the gap -- largest for
    ATTENTION, which acts on long-range context -- matches finding 173 (a 2K-token proxy is exploited on what it cannot see).
    Finding 19's 'the W axis does not care' held for whole-W variation, not for the attention / MLP split's finer choices.
    (user: "testing on gov docs might be unfair"): the yardstick below was the gov arm's own corpus. Symmetric re-measure
    of the same fronts running: held-out wikitext windows (the wikitext arm's corpus) and narrativeqa 8 x 8K (used by neither).
    Wikitext is rejected only if it is also worse on the neutral corpus and the gov gap is not mirrored on wikitext.
    SYMMETRIC RESULT (2026-10-21 23:20; same fronts, gap wikitext vs gov at matched cost, 95% doc bootstrap):
                         gov docs 8-15 (gov's corpus)   wikitext windows (wikitext's)   narrativeqa 8 x 8K (neither)
      Llama attention    +16.9% [+10.6,+24.0]           -3.3% [-5.3,-1.4]               -0.1% [-7.0,+8.2]
      Llama MLP           +6.2% [ +4.2, +9.1]           -3.3% [-5.5,-1.5]              +11.8% [+5.8,+17.9]
      Qwen attention      +7.7% [ +5.4,+10.3]           -2.6% [-4.1,-1.1]               +2.1% [-0.7,+4.4]
      Qwen MLP            +5.0% [ +3.5, +6.8]           -1.8% [-2.6,-1.0]               +3.3% [+1.4,+4.9]
    -> ASYMMETRIC: each search wins on its own corpus, but the gov-searched fronts lose only 2-3% on wikitext while the
    wikitext-searched fronts lose 5-17% on gov; on the neutral long corpus attention TIES and MLP is worse with wikitext in
    both models. Gov-searched configs generalise better -> gov stays the stage-1 calibration set for all components (the
    user's rule: one calibration set per arm). Correction to the earlier reading: the long-range ATTENTION explanation is not
    supported (attention ties on the neutral corpus); the robust loss is MLP.

297. P2 -- SELECTION AS MULTI-FIDELITY BEST-CONFIG IDENTIFICATION (GP, LOSS PRIOR, SHARED PER LENGTH) DOES NOT BEAT 'RUN THE
    LOSS TOP-K, KEEP THE BEST SEED' (2026-10-21; user: change the design, not another proxy). Offline simulation on the RULER-
    labelled panel pool: targets = benchmark budgets per length (configs within +-2% memory, 6-41 each), a run reveals seed 1 (top-6
    tasks), the choice is scored on seed 0 (13 tasks). Mean seed-0 regret (RULER points) at K runs per target, pooled over lengths:
                    K=1    K=2    K=3    K=4
      Llama LOSS    2.83   2.25   1.56   1.14     Qwen LOSS    1.64   1.33   1.04   1.00
            GP      2.62   2.10   1.64   1.31          GP      1.79   1.41   1.11   1.05
            GPbox   3.02   3.02   2.19   1.70          GPbox   2.69   2.69   1.43   1.25
    (LOSS = run the K lowest-loss configs, keep the best seed 1; GP = GP on seed-1 scores with a loss-linear prior mean, RBF over
    loss / memory / part sizes, observations shared across the length's targets, UCB acquisition, posterior-mean choice; GPbox =
    no sharing). Pre-fixed rule (GP lower than LOSS at K >= 2 in both models) NOT met: the loss is already a strong prior inside
    a budget, and with seed noise of ~1-2 points the GP's exploration spends runs the loss top-K spends better; pooling across
    budgets matters (GPbox far worse). At K = 3-4 the remaining regret (1.0-1.6 points) is at seed-noise level -> inside the
    labelled pool, selection is not the bottleneck; CANDIDATE coverage is (configs the loss ranks low, e.g. the Llama 128K
    MCKP-like ones, never reach the top-K).

296. P2 -- A LENGTH-CONTINUOUS PRICE MODEL DOES NOT EXTRAPOLATE ACROSS LENGTHS; LLAMA 128K IS A CLIFF, NOT A SMOOTH TREND
    (2026-10-21; user: "how can we solve the first problem?" -- the loss cannot see the length-dependent trade-offs).
    Model: RULER@L ~ intercept_L + f(log loss, log memory) + sum_p (a_p + b_p log L) * part_p (attention / MLP bits, K / V bits,
    K / V kept), ridge, fitted on the RULER-labelled panel pool (Llama 390 / 75 / 137 / 126, Qwen 326 / 76 / 122 / 99 configs at
    16 / 32 / 64 / 128K), LEAVE ONE LENGTH OUT. Same-memory pair order (|dRULER| > 2) at the held-out length:
                    16K     32K     64K     128K    mean   | in-length model (uses that length's labels, leave-window-out)
      Llama loss    0.830   0.705   0.759   0.554   0.712  |
            length  0.720   0.833   0.728   0.432   0.678  | 0.772 0.821 0.630 0.737 (0.740)
      Qwen  loss    0.773   0.843   0.726   0.685   0.757  |
            length  0.899   0.857   0.802   0.629   0.797  | 0.912 0.814 0.786 0.721 (0.808)
    -> pre-fixed rule (beat the loss in BOTH models) NOT met (Llama worse). Interior lengths (32K / 64K) interpolate well
    (Llama 32K +0.13, Qwen 64K +0.08); the ENDPOINTS fail, worst Llama 128K (0.43, regret 11.6 points): Llama's 128K trade-off
    is not a smooth continuation of 16-64K (a length cliff, cf. "Length, Not Bit Width", NeurIPS 2026). Where the loss is a coin
    flip (Llama 128K 0.55) only labels AT that length help (in-length 0.74); elsewhere in-length models can be worse than the loss
    (Llama 16K / 64K) -> the gated per-length correction (209) is the right structure, and the long lengths need their own labels
    / benchmark checks; no short-context or length-interpolated substitute was found.

295. [CORRECTED 2026-10-21, see the note at the end] P1 -- STAGE-1 BACKGROUND TEST ON SUMMED PREDICTIONS; COMPONENTS INTERACT UNIFORMLY
    (2026-10-21; user: "use FP16 on the other targets in the 1st search", "combine the components one by one / repeatedly").
    Every component of four measured 1,053-config grids (Llama 17 / 17 / 17, Qwen 14 / 9 / 21 attention / MLP / KV parts)
    measured ALONE on three backgrounds -- the other parts at 4 bits (current stage 1), in FP16, or taken from a real mid-budget
    16K final ('partner') -- same regret documents / window as the grids. Additive prediction of the grids' measured objective:
                      in-box Kendall tau (40 / 37 boxes)      pick regret (measured, % above the box's best)
      Llama  4-bit 0.893   FP16 0.886   partner 0.936      4-bit 0.56%   FP16 1.10%   partner 0.49%
      Qwen   4-bit 0.889   FP16 0.817   partner 0.900      4-bit 0.91%   FP16 1.71%   partner 1.12%
    -> pre-fixed rule (FP16 iff better on tau AND regret in both models): KEEP THE 4-BIT BACKGROUND; the FP16-background
    stage-1 searches (bg16, jobs 1208542-47, 0.1-1 h in) were cancelled. Reconciles with 292: for SINGLE modules a 4-bit
    background puts the step at the noise floor, so FP16 is better there (the knapsack); for WHOLE components the signal is
    large and the realistic context matters: FP16 over-states each component's damage because components are SUB-ADDITIVE.
    Pairs of components on an FP16 background (4 x 4 per pair): interaction = -20% .. -29% of the pair's excess loss (median;
    attention+MLP -23% / -29%, attention+KV -20%, MLP+KV -20% / -21%, Llama / Qwen), uniform across pairs, and the additive sum
    still ranks the pairs at tau 0.93-0.98 -> no pair interacts specially (no grouping / order to choose for a sequential
    composition), and the composition stays monotone (the product of component sets keeps the joint ordering, Thm 1).
    A realistic partner context ranks best (Llama +0.04 tau over 4 bits; Qwen +0.01, regret mixed) -> refreshing the stage-1
    context with real partners (cooperative-coevolution style) is a modest, possible second pass; not a priority.
    PER MEMORY BAND (boxes split into thirds of each length's budget range; in-box tau / pick regret %; 4-bit | FP16 | partner):
      Llama low  0.852 / 0.23 | 0.845 / 0.42 | 0.921 / 0.09    mid 0.933 / 0.82 | 0.910 / 1.81 | 0.958 / 0.61
            high 0.906 / 0.73 | 0.916 / 1.29 | 0.935 / 0.89
      Qwen  low  0.824 / 1.50 | 0.735 / 1.96 | 0.875 / 1.22    mid 0.946 / 0.57 | 0.881 / 2.10 | 0.936 / 1.17
            high 0.928 / 0.31 | 0.876 / 0.74 | 0.895 / 0.86
    -> the best background is the one CLOSEST to the configs being compared: the mid-budget partner wins the low (both
    models) and mid (Llama) bands, 4 bits wins Qwen's mid / high bands, FP16 (farthest from any deployment) is never clearly
    best. 4 bits is not a principled choice -- it is the max option the search space freezes at, and it matches only the
    high-budget context; a budget-matched background is the principled one.
    CORRECTION (user: "MCKP is better with FP / BF16 -- why not in our 1st search? why are you considering the joint effect with
    prediction?"): this test scored SUMMED component losses against whole configs -- the knapsack's additive model, which also
    depends on each component's ABSOLUTE scale (FP16 inflates every component's damage because components are sub-additive).
    Our pipeline never sums component losses: stage 2 measures whole configs, and stage 1 only has to ORDER the configs of ONE
    component at the SAME cost (who enters the set). That is what the FP16 reference improved for the knapsack (noise-floor
    ordering). So the cancellation of the FP16-background stage-1 searches was based on the wrong criterion. Relaunched them
    (smargin, each axis's window: Llama W stride 32 / last 128, all KV and Qwen 128 / 512; jobs 1214200-05, Llama KV included)
    and the RIGHT test: within-component same-cost ordering (scratchpad/wc_build.py -> 2610210000_<m>_wctest, jobs
    1214194-99): per component, 4 cost levels x 8 same-cost band configs, each alone on 4-bit / FP16 backgrounds and inside 3
    real contexts (16K finals at a low / mid / high budget); Kendall tau per level x context; rule fixed in wc_eval.py.
    RESULT (2026-10-21 17:40): same-cost ordering ALONE vs INSIDE real configs, Kendall tau 4-bit | FP16 background (top-1
    regret = in-context loss of the background's best vs the in-context best):
      Llama  attention 0.696 | 0.732   MLP 0.655 | 0.690   KV 0.619 | 0.679   all 0.657 | 0.700 (+0.044 [-0.006,+0.097]);
             top-1 regret 0.27% | 0.07%
      Qwen   attention 0.583 | 0.601   MLP 0.839 | 0.810   KV 0.351 | 0.387   all 0.591 | 0.599 (+0.008 [-0.048,+0.067]);
             top-1 regret 0.63% | 0.33% (KV 0.94% | 0.08%)
    -> FP16 orders same-cost configs at least as well in 5 of 6 components and halves-to-quarters the top-1 regret, but
    neither model's CI excludes 0: by the pre-fixed rule the test does NOT establish FP16 (default stays 4-bit). It also
    shows nothing against FP16, so the end-to-end comparison decides: the FP16-background stage-1 arms (gov s1bg, wikitext
    s1wb) run to stage 2 + selection + RULER next to the 4-bit arms. Qwen's KV ordering is weak with either background
    (tau 0.35-0.39): Qwen's same-cost KV configs rank differently inside different weight contexts.

294. P1 -- EARLY READ: THE KNAPSACK POINTS IN THE STAGE-1 SETS CLOSE THE HIGH-BUDGET SEARCH MISS ON THE OBJECTIVE (2026-10-21,
    v2 stage 2 at round 114 (Llama) / 122 (Qwen) of 200). Same rounds, same search documents: best measured objective in each
    budget box, v1 (NSGA stage-1 sets) / v2 (NSGA U knapsack, 10% band, one window) / the MCKP pick:
      Llama 16K 4.53 0.899 / 0.855 / 1.018, 5.25 0.430 / 0.411 / 0.440; 64K 5.30 0.927 / 0.860 / 0.964, 6.97 0.329 / 0.299 / 0.313;
            128K 5.93 1.087 / 1.032 / 1.265, 6.75 0.647 / 0.607 / 0.676, 7.16 0.526 / 0.491 / 0.528
      Qwen  16K 4.39 0.764 / 0.728 / 0.815; 64K 5.46 0.467 / 0.437 / 0.447, 5.93 0.332 / 0.299 / 0.309; 128K 5.87 0.530 / 0.492 /
            0.512, 6.48 0.378 / 0.340 / 0.340
    -> v2 is below BOTH v1 and the MCKP pick at 25 / 30 Llama and 23 / 25 Qwen budgets (exceptions: the lowest budget of each
    length, Llama 128K 8.80 / 9.21 -- the top corner where the v2 box is thinner). The search miss of 290 is a stage-1-set
    problem and the knapsack points fix it on the objective; RULER of the v2 selection (after round 200) decides adoption.

293. P2 -- 128K: WHO WINS IS DECIDED BY THE PRICE OF KV vs WEIGHTS, AND BOTH METHODS MISPRICE IT IN OPPOSITE DIRECTIONS
    (2026-10-21; user: "why does even MCKP show better in the low-mid band of 128K Llama and vice versa in Qwen?").
    (a) What RULER pays for, per 0.1 GiB moved INTO a part between same-memory configs (+-1%; every config with RULER seed 0;
        differences between parts are identified, the common level is not):
          16K   Llama attention -0.03, MLP -1.42, K +4.63, V -6.16 | Qwen attention +5.96, MLP +1.40, K +9.20, V -3.83
          128K  Llama attention +1.23, MLP +0.40, K -0.21, V -0.71 | Qwen attention +0.70, MLP +2.15, K +0.31, V +0.93
        At 16K, K is the best place for memory; at 128K a GiB of K covers 8x fewer bits per token and WEIGHTS win: moving
        0.1 GiB from K into MLP is worth +0.6 (Llama) / +1.8 (Qwen) RULER@128K points, into attention +1.4 (Llama).
    (b) Neither method measures 128K: the 4-D objective scores 4K-token windows, the knapsack's marginals 8K documents. Each
        prices 128K KV from short context, in a model-dependent direction:
          Llama: our finals keep MORE K than MCKP (128K 5.93: K 2.16 bits / 73% kept vs 2.03 / 62%, MLP 2.52 vs 2.85; 6.75:
                 K 2.84 / 83% vs 2.44 / 76%, MLP 2.88 vs 3.30) -- the Llama objective / KV front over-prices K (288b, 289);
                 MCKP moves that memory into MLP / attention and wins (-9.7*, -3.2*, -2.8*). At 5.52 MCKP cuts K to 57% kept
                 and loses (+4.8* for us): below that K floor retrieval collapses.
          Qwen:  MCKP keeps MORE K / V than our finals (5.87: K kept 88% vs 84%, V kept 88% vs 77%, MLP 3.27 vs 3.37; 6.17:
                 K 3.36 bits / 91% vs 3.07 / 82%, MLP 3.58 vs 3.86): its FP16 K price relative to MLP per GiB at 128K is 0.72
                 vs 0.43 for Llama (attention 5.8 vs 4.1) -> it buys KV that RULER@128K does not pay for; we win
                 (+9.1*, +4.4*, +3.9*, +3.5*).
        In both models the config holding more WEIGHT bits at the same 128K memory wins at the low-mid budgets; at high budgets
        both are near-max on weights and tie.
    (c) Consequence: the KV-vs-weight exchange rate is LENGTH-dependent (K: best use of memory at 16K, worst at 128K) and no
        short-context proxy carries it. Our selection's seed-1 step cannot fix it when all candidates share the objective's KV
        bias, and the attention-share step keeps KV fixed. -> a selection level that moves memory between KV and weights at
        that length's budget ("KV pays": K / V channels or bits down, weights up; and the reverse), chosen by RULER seed 1 at
        that length, is the benchmark-aware step for long lengths (finding 289 proposed the K-pays level).

292. P1 -- WHY THE FP16-REFERENCE KNAPSACK IS BETTER, AND WHAT IT MEANS FOR STAGE 1 (2026-10-21; user: "analyze deeply why do
    current mckp results increase", "set fp16 on the other targets when we search on a target"). Same proxy for both runs (gov
    smargin, stride 128 / last 512, 8 docs @8K); Delta = loss increase of moving ONE module from 4 bits to an option, measured
    with every other module at 4 bits ('4-bit reference', run 2610142228) or in FP16 (2610190720, Delta = d - d_ref).
    (a) NOISE FLOOR. From 4 bits the 3-bit step is <= 0 in 38-59% of q / k / gate / K / V modules (Llama), 25-61% (Qwen); 40% /
        36% of all within-module pairs are non-monotone (fewer bits measured LESS harmful). From FP16: 0-3% <= 0 (V 12-41%),
        16% / 14% non-monotone. Across modules the two references barely agree on the 3-bit step (Spearman 0.04-0.47) -> at fine
        steps the 4-bit-reference ordering is mostly noise; the knapsack treats the <= 0 steps as free.
    (b) NON-UNIFORM MASKING. The FP16 price (loss per saved bit) is 2.6-4.7x the 4-bit one for weight linears but 4.5-8.9x for
        K (Llama; Qwen 5.6-7.6x) and 5-7x for 2-bit V: a 4-bit background hides K damage most (K acts through the softmax, whose
        inputs are already perturbed by every other 4-bit layer). So the 4-bit reference under-prices K by ~2x relative to the
        weights: converged 4-bit-reference picks hold K at ~1.9-2.4 effective bits at EVERY budget, FP16-reference picks up to
        3.4-3.9 bits / 95-100% kept (figure recent_56).
    (c) SUB-ADDITIVITY. Summed one-at-a-time FP16 damages over-count the all-4-bit model 3.5x (Llama 0.96 vs 0.27) / 5.5x
        (Qwen) -> additive predictions are good for RELATIVE prices near the top of the range and break when many modules are
        low (why MCKP loses by 5-11 RULER points at low budgets).
    (d) THE FP16 PRICES TRANSFER TO JOINT CONFIGS. Additive prediction of the measured 4-D objective of whole configs (grids of
        1,053 configs each, regret documents): in-box Kendall tau 4-bit reference -> FP16 reference: Llama 0.69 -> 0.80 (v2
        grid), 0.72 -> 0.82 (old grid); Qwen 0.74 -> 0.80, 0.77 -> 0.80; Spearman 0.93 -> 0.98 (Llama).
    (e) WHERE RULER GAINS (MCKP now minus earlier, mean over 10 budgets): Llama 16K cwe +21.7, fwe +7.0, single / multikey
        +4-5; 64K multikey_2 +11.4, cwe +11.2, vt +10.8, multikey_3 +9.4; 128K +8.6 .. +24.2 on every task but cwe (multikey_2
        +24.2, multikey_3 +19.2); Qwen 16K cwe +13.2, vt +9.7, qa_squad +7.6, multikey_3 +7.4; 64K multikey_3 +12.2, fwe +12.0 ->
        hard retrieval (similar keys) and aggregation: the tasks that need K (and attention) precision.
    -> The same 4-bit background is used by EVERY stage-1 search (a weight search runs with the KV cache and the other weight
    group at 4 bits; the KV search with all weights at 4 bits), so stage-1 losses carry the same noise floor and the same K
    under-pricing. Stage 1 with the other targets in FP16 (search.py --background fp16, search.sh BACKGROUND=fp16; stored archs
    / complexity unchanged) launched for both models x attention / MLP / KV (jobs 1208542-47, same budgets as before: W 100
    it. / 200 DOE, KV 200 it. / 300 DOE, profile gov_smargin_pp512_s128_chat). Pending for the attribution: 4-D objective of
    the earlier MCKP versions' picks (1208548-51) and RULER@16K of the converged 4-bit-reference picks (1208553 / 1208559);
    the grid-component background test (bgtest 1208498/9).
    ATTRIBUTION ON THE 4-D OBJECTIVE (held-out documents 8-15; mean over the budgets of a length; lower = better), picks of
    earlier MCKP (4-bit reference, 400 DP bins, +-0.5% box) / 4-bit reference, 400 bins, memory <= budget / 4-bit reference,
    converged (20000 bins) / FP16 reference, converged (now):
      Llama 16K 1.033 / 1.124 / 1.174 / 0.749   32K 0.921 / 1.030 / 1.070 / 0.643   64K 1.061 / 1.109 / 1.128 / 0.738
            128K 1.018 / 1.056 / 1.084 / 0.687
      Qwen  16K 0.841 / 0.894 / 0.933 / 0.668   32K 0.823 / 0.888 / 0.927 / 0.682   64K 0.859 / 0.936 / 0.968 / 0.702
            128K 0.855 / 0.958 / 0.996 / 0.679       (search documents: same ordering)
    -> under the 4-bit reference, solving the knapsack MORE exactly made the picks WORSE (+4..+15%: the additive model built
    on noise-floor marginals is wrong, so its exact optimum is worse than an under-resolved one); the FP16 reference alone cuts
    the objective by 26-36%. The whole MCKP improvement is the reference. (RULER@16K of the converged 4-bit-reference picks:
    mkfine_s0 1208553 / 1208559, running.)
    CORRECTION (2026-10-23, deck session): the two marginal runs did NOT use the same proxy -- run 2610142228 (4-bit reference) is
    gov_smargin_pp128_s32_chat (answer window 128 tokens, stride 32; out/actquant/search_mckp/1144894.out), run 2610190720 (FP16
    reference) is gov_smargin_pp512_s128_chat (window 512, stride 128; 1188187.out). (a) the noise floor and (b) the price ratios
    therefore mix the reference with a 4x shorter scored window, and "the whole MCKP improvement is the reference" is not isolated;
    a clean attribution needs the 4-bit-reference marginals re-measured on pp512_s128 (or FP16-reference on pp128_s32).

291. [WITHDRAWN AS A METHOD STEP 2026-10-22 -- hand-built levels are a heuristic; selection uses the one-time reference benchmarks (300); the Qwen finals it produced stay only as the measured 'previous final'] P2 -- QWEN: THE ATTENTION-SHARE STEP IS ADOPTED AS THE LAST SELECTION STEP (2026-10-20; findings 189-194 re-introduced on
    the 4-D finals). Around each budget's current final (rule 'one seed+grid') the rule-built levels a+0.5 / a+1 / a=4 (MLP pays,
    KV untouched, weight memory <= the final); RULER seed 1 (top-6 tasks) chooses per budget (ties keep the final); seed 0
    reports. Chosen level minus current final / minus matched grid (* = 95%):
      16K  4.03 a+0.5 +0.5 / +6.1*, 4.21 a+1 -0.1 / +9.0*, 4.39 a=4 +2.2* / +3.3*, 4.57 a=4 -0.8 / +0.4, 4.75-5.48 final
      mid  4.12 a=4 +0.2, 4.30 a+1 +1.2, 4.48 a=4 +2.3* / +2.9*, 4.66 a+1 +0.4, 5.39 a+1 +0.1, rest final
      32K  -1.4 +2.0 +2.2* +0.8 -0.1 -1.0 -0.7 -0.1 +0.8 (all a+0.5 / a+1), 4.20 final
      64K  4.53 a=4 +8.5* / +5.9*, 5.23 -0.5, 5.93 -0.8, 6.17 -0.2, rest final
      128K 4.96 +1.4, 5.26 +0.7, 5.56 +1.6 / +3.5*, 5.87 a=4 -1.3, 7.08 +0.3, rest final
    -> 4 better / 0 worse (better >= worse at every length, no new significant loss vs the matched grid): ADOPTED by the rule
    fixed before the runs. Gains sit at low budgets, where the loss under-prices attention (266, 275); one RULER seed over
    three structured levels is enough (no new search objective). Llama (moo4_sm) seed 1 still running. The selection rule is
    now: loss shortlist -> held-out documents -> objective / calibrated picks + grid -> RULER seed 1 -> attention-share level
    (RULER seed 1). The v2 stage-1 rerun (290) is judged with the same rule.

290. P1/P2 -- THE FP16-REFERENCE MCKP IS A STRONG BASELINE AT MID / HIGH BUDGETS (2026-10-20; user: "why are the MCKP results
    quite low?"). mckp_picks.py: the W / KV knapsack over single-module marginals measured FROM FP16 (the stage-1 proxy for
    both axes), converged DP (20000 bins), one pick per budget with memory <= budget. RULER seed 0 with KV rotation (same
    harness as every arm), paired per budget, current 4-D final (rule 'one seed+grid') minus MCKP (* = 95%):
      Llama 16K  +10.7* +4.9* +8.9* +4.9* +1.0 +0.7 -1.3* -1.8* -0.8 +0.2 | mid +11.3* +9.6* +8.9* +0.9 +0.7 -0.5 -1.6* -1.1* -0.1
            32K  +10.8* +1.6 +3.3* +0.7 +0.7 +0.7 -1.2 -0.1 -1.6* -0.9 | 128K +4.8* -9.7* -2.5 -3.2* -2.8* -1.8 -0.1 -0.2 +0.1 -1.1
      Qwen  16K  -0.0 -1.4 -0.3 +0.7 -1.9* -0.6 -0.6 +0.0 -0.7 | mid -0.5 -0.3 +0.7 -1.6* -0.4 -0.6 -0.4 +1.1*
            32K  all within noise | 128K +9.1* +3.0 +4.4* +1.5 +3.9* +3.5* +1.7 +0.0 -0.1          (64K pending)
    -> Llama: final better at 10 budgets (all low budgets, by 5-11 points), MCKP better at 8 (mid / high, by 1-2 points at
    16K / 32K and 3-10 points at 128K 5.93-7.16); Qwen: final 5 / MCKP 2. The old MCKP numbers were low because of the
    under-resolved DP and the all-max reference (286), not the harness. Allocation: MCKP holds MORE attention (3.5-3.98 bits),
    more K bits and K kept, and LESS V (2.0-2.9 bits even at high budgets); at Llama 128K 5.93 it has the final's attention
    (3.70) but +0.33 MLP bits paid by K (2.03 vs 2.16 bits, 62% vs 73% kept). The losses are spread over all RULER tasks, not
    one. The additive model itself is no guide: it predicts MCKP better than the final at almost every budget, including the
    low budgets where it loses by 10 points (additivity breaks there, as before).
    DIAGNOSIS -- A SEARCH MISS, NOT AN OBJECTIVE BIAS (the 4-D objective of final / grid / MCKP picks re-measured on the search
    documents and on held-out documents 8-15, save/awq_table/2610200000_<m>_mckpdiag; rule fixed before: MCKP better on held-out
    at most of the budgets where it wins RULER -> search miss). Llama, the 8 budgets MCKP wins on RULER: held-out objective
    prefers MCKP at 6/8 (only 128K 5.93 / 6.34 are objective bias: objective 1.08 vs 1.25 for the final, RULER -9.7 for it);
    the 10 budgets the final wins: held-out prefers the final at 9/10 -> the objective tracks RULER both ways. At HIGH budgets
    the MCKP pick has a lower search-document objective than EVERY config the 4-D search measured in that budget's box
    (although those values carry the winner's curse): Qwen 16/45 budgets (all of 16K >= 5.0, 32K >= 5.23, 64K >= 5.46,
    128K >= 5.87), Llama 9/49 (32K 5.28 / 5.61, 64K 5.58 / 5.86 / 6.97 / 7.25, 128K 7.57 / 7.98 / 8.80). Its components are
    NOT in the space the 4-D search combines: each MCKP attention / MLP / KV part differs from the nearest member of the
    stage-1 archives with <= its memory by 0.1-0.35 bits per layer entry on average -> the stage-1 NSGA sets miss the per-module
    allocations that are best at high budgets (as search_mckp.py found for W in 2026-07: MCKP >= NSGA above ~3.1 bits, worse
    below 2.7). -> NOT a selection fix: seed-1 runs on MCKP picks cancelled. Next (P1): does the per-axis knapsack beat the
    stage-1 fronts on their own stage-1 proxies (2610200000_<m>_s1mckp_{w,kv}, envelope points + front anchors in one job)?
    If yes, the stage-1 sets become NSGA front U per-axis knapsack envelope (marginals already measured) and stage 2 is rerun.
    WHY THE KNAPSACK IS BETTER NOW (user: "the previous results were not"): the REFERENCE the single-module losses are measured
    from, not the DP resolution. Measured from the all-4-bit model, a module's 4 -> 3-bit step is at the noise floor (median
    0.0002-0.0013, <= 0 in 32-59% of attention / MLP / K / V modules; clamped to 0 = free), so the knapsack quantises attention
    and K "for free" and stops spending on them (converged 4-bit-reference picks: attention ~3.1-3.3 bits, K ~1.9-2.4 effective
    bits at every budget). From FP16 the same step is 10-25x larger (median 0.005-0.012) and <= 0 in 0-3% of attention / MLP / K
    modules (V stays cheap: 0.0008, 12-14%), so attention and K are priced and kept (3.6-3.9 / up to 4 bits). Converging the DP
    alone moved the picks the WRONG way (less attention). RULER of the earlier picks (4-bit reference, 400 bins, +-0.5% box) vs
    now: Llama 75.3 -> 79.8 (16K), 47.5 -> 61.0 (128K); Qwen 83.6 -> 87.5 (16K), 64.5 -> 68.3 (64K). Figures recent_55-59
    (viz_recent_progress.py VIZ_ONLY=oct21).

289. P1/P2 -- LLAMA ON THE SMARGIN STRIDE-128 KV FRONT (user: "rerun kv llama search with smargin and 2nd search"; 2026-10-20).
    KV search gov_smargin_pp512_s128_chat (5,485 configs, eps-set 4,503) -> 4-D stage 2 moo4_sm (50 x 200, 10,520) -> rule 'one
    seed+grid' with the grid rebuilt on the same fronts as candidate and baseline. RULER seed 0, paired per budget (* = 95%):
      vs that matched grid:   16K +26.7* +4.7* -1.0 = = +1.1 +1.3* = = -0.2 | mid +3.5* = +8.4* = = -0.3 +0.1 +0.4 +0.2
                              32K +9.4* +1.2 +0.7 = +1.4 +0.6 +0.2 +0.8 = +1.3* | 64K +1.4 +3.7* -2.5 +0.4 +1.1 +2.2* +0.9
                              +1.6* +0.4 +1.6* | 128K +9.5* -1.7 +1.0 = +0.9 +2.4 = +0.2 = -0.9   -> 12 better / 0 worse / 37 tie
      vs the OLD Llama final (margin KV front, moo4_s128): 1 better / 5 worse / 43 tie -- 16K 4.35 -4.1*, 64K 4.75 -4.3*,
                              128K 5.52 -7.5*, 5.93 -9.0*, 7.16 -3.5*;  vs the old grid: new 15 / 4 / 30, old 11 / 2 / 36.
    Where the new finals lose they hold LESS attention (-0.16 .. -0.56 bits) and MORE K bits than the old ones (128K 5.52:
    attention 2.75 vs 3.19, K 2.03 vs 2.00 bits / 65% vs 61% kept; 7.16: attention 3.43 vs 3.99, K 2.81 vs 2.31): the same
    mechanism as 288b -- the long-window smargin objective pays K and starves attention; the one-seed step recovers it against the
    weak matched grid but its candidates are all attention-light. -> success criterion met vs the matched grid, but the rerun is
    not better than the margin-KV run. Testing the attention-share moves (189-194; MLP pays) on these finals now; if they cannot
    recover the 128K cells, the move set needs a K-pays level (attention up, K down at that length's memory).

288. P2 -- WHOLE-BOX PER-LAYER SELECTION FAILS ON REAL PICKS; LLAMA'S NEW OBJECTIVE STARVES ATTENTION AT LOW BUDGETS (2026-10-19).
    (a) Qwen, every measured config of the 4-D archive in the budget box (7-409) scored by the per-layer model fitted leave-window-
        out (labels within +-2% of the budget excluded), top-1, RULER seed 0 vs the current 4-D final (shortlist + held-out + one
        seed + grid): 0 better / 6 worse / 39 tie of 45 -- worst at the lowest budgets (128K 4.65 -11.0*, 4.96 -5.8*; 64K 4.29
        -4.7*, 4.76 -2.3*; 16K 4.03 -3.3*, 4.57 -1.7*). NOT adopted (pre-fixed rule). The model picks configs at loss rank 25-143,
        far from the labelled pool it was fitted on: finding 282's replay (regret 2.90 -> 1.75) ranked only LABELLED configs, so it
        never tested extrapolation into the unlabelled box. Next: keep the loss as the prior (rerank only near-loss-best configs) or
        add model uncertainty; the one-seed check stays.
        Follow-up (2026-10-20): the losing picks were FAR from the labelled configs (nearest-label distance, standardised per-layer
        features, median 0.67 vs 0.50 for the others and 0.44 for the current finals; corr(diff, distance) -0.32). A lower
        confidence bound (ridge + GP residual, mean - 1.0 x sd, kappa fixed a priori, leave-window-out) removes the 128K failures
        (now +1.8 -0.3 = +0.5 -0.7 +1.0 +0.4 +0.8 =) but keeps three (16K 4.03 -3.3*, 64K 4.29 -4.7*, 5.00 -2.3*): 0 better / 3
        worse / 42 tie -- NOT adopted. Model-only candidates do not beat the one-seed choice among structured candidates.
    (b) Llama grid on the smargin stride-128 KV front, picked by the arms' objective (regret-16 docs, stride 128 / last 512), vs
        the old grid (stride-32 KV front, picked on docs 0-7 @8K, stride 32 / last 128): 8 better / 10 worse / 31 tie; the losses
        are the LOWEST budgets (16K 4.17 -16.2*, 4.35 -8.8*; 32K 4.64 -7.3*; 64K 4.75 -5.7*, 5.03 -5.1*). Same budgets: the new
        picks move bits from attention to KV (16K 4.35: attention 2.62 vs 3.11, K 3.34 bits / 95% kept vs 2.56 / 85%; 64K 5.03:
        attention 2.87 vs 3.74). The long window prices KV higher (267) and so under-prices attention even more than the short
        one -- RULER disagrees at low budgets. Llama stage 2 (moo4_sm) uses the same objective, so its selection must correct it.

287. P1/P2 -- QWEN 4-D STAGE 2 vs THE MATCHED GRID; FIRST LONGBENCH-E (2026-10-19; user: "grid from the same 1st search?",
    "also benchmark LongBench-E"). Matched grid = the same 9 x 9 x 13 split grid over the SAME stage-1 fronts as the arms, picked by
    the arms' own objective (16 regret documents @4K, stride 128 / last 512); before it was picked on the 8 stage-1 documents @8K.
    RULER seed 0, 4-D final (moo4_reg, rule 'one seed+grid') vs matched grid, paired 650 examples, per budget (* = 95%):
      16K   +5.6* +9.1* +1.1 +1.2 = +2.3* +2.8* +1.0 -0.1      16K-mid +1.6 = +0.6 -0.5 +1.3 +0.5 +0.4 -0.1
      32K   = +1.7 -0.2 -1.3 = -0.4 +2.4* = +0.9 +0.4          64K     +0.8 -2.6 = = +1.7 -0.1 -0.4 = +0.6
      128K  +5.9* -1.4 -0.1 +1.9 +1.2 = +0.8 -1.7* -0.2
    -> 6 better / 1 worse (128K 6.78 GiB) / 38 tie of 45 (vs the old grid: 7 / 0). Wins sit at the lowest budgets.
    LongBench-E (13 datasets, dataset mean, paired bootstrap over 3,668 examples), 16K budgets, RULER-selected 4-D final vs the
    old grid pick: 4.03 +6.4*, 4.21 +9.1*, 4.39 +0.6, 4.57 -2.4*, 4.75 same, 4.93 0.0 (5.12-5.66 pending) -- the low-budget gain
    transfers; the 4.57 loss is what a RULER-only selection costs on another benchmark (-> per-benchmark selection).
    Whole-box per-layer selection (leave-window-out, top-1 without a seed) vs the 4-D final so far: 0 better / 2 worse
    (16K 4.03 -3.3*, 4.57 -1.7*) / 18 tie, 25 pending -- not adopted unless the rest reverses it (pre-fixed rule).

286. MCKP BASELINE: W/KV AND ATTENTION/MLP/KV KNAPSACKS ARE THE SAME -- THE OLD MCKP WAS AN UNDER-RESOLVED DP (2026-10-19;
    user: "why do the W/KV and attention/MLP/KV MCKP differ? I think there is no difference" -- correct). The loss model is additive
    and memory is linear in bits, so splitting the W budget into attention + MLP cannot change the optimum. The gap seen at first
    (attention/MLP/KV 9-17% lower predicted loss) was DP RESOLUTION: search_mckp.solve_axis bins the cost span into 400 states and
    keeps one per bin; with 224 W modules that is not converged. Llama, same marginals, best predicted added loss at total W bits
    2.4 / 2.8 / 3.2: 400 bins W 1.512 / 0.648 / 0.213 vs attention+MLP 1.213 / 0.494 / 0.134; 4000 bins 1.205 / 0.492 / 0.134 for
    BOTH; 20000 bins 1.2045 / 0.4921 / 0.1340 for both. Consequences: (a) the previous MCKP baseline (joint W/KV, 400 bins) was
    up to 24% worse than the knapsack optimum it claims; (b) the MCKP baseline is now the converged knapsack optimum per budget
    (memory <= budget, no box, no grid, no measured re-pick; cpu_jobs/actquant_twin/mckp_picks.py = the standard W / KV knapsack -> *_mckpopt_fine, 20000 bins; all
    98 picks changed vs 400 bins, predicted loss 2-25% lower); (c) search_mckp.py's fallback resolution is now span / 20000.

285. P2 -- WHAT DRIVES THE 3-D / 4-D PICK DIFFERENCES ACROSS ALL BUDGETS (arms_diff.json + arms_cover.json; 2026-10-19; user:
    "analyze the 3d 4d difference more"). RULER seed 0, 4-D minus 3-D, budgets where the final picks differ (Llama 44, Qwen 36):
      Qwen: tracks the ATTENTION bits -- rank corr +0.54 (early / mid / late thirds +0.48 / +0.48 / +0.59), MLP -0.32 (late -0.41),
            eff-KV 0.00; OLS +4.7 +- 0.8 RULER pts per attention bit, R2 0.59; the pick with more attention wins 77% of the
            differences > 0.5 pt; equal attention amount -> |diff| median 0.26 (vs 0.82).
      Llama: weak -- attention +0.24 (early +0.30), KV -0.15, R2 0.08; more attention wins 53%; the pick with the HIGHER search
            loss tends to do better (+0.38, p 0.02): among near-ties the loss is noise; seed 1 agrees in sign 74% (+0.46).
      Where: the significant / large differences sit at the LOWEST budgets of each length (Llama 16K-mid 4.26 +6.8, 64K 5.03 -7.1,
            16K 4.17 -3.0, 32K 4.64 +2.9; Qwen 128K 4.65 +5.7, 16K 4.03 +2.7); mid / high budgets are ties within noise.
      Tasks: Llama -- retrieval (niah_multikey_3 +4.2, multivalue +3.2, multiquery +2.6, fwe +2.4); Qwen -- QA (hotpot +3.1,
            squad +2.5), multikey_3 +2.8, cwe +1.7.
      Sources: 8 / 11 significant differences are stage-2 vs stage-2 picks; 3 involve a grid pick.
      Beyond chance? Qwen 7 significant of 36 differing budgets (5% chance: 1.8; P = 0.003) -> real; Llama 4 of 44 (chance 2.2;
            P = 0.18) -> mostly noise except the two large ones. The 4 largest (Llama 16K-mid 4.26 +6.8 4-D, 64K 5.03 +7.1 3-D;
            Qwen 128K 4.65 +5.7 4-D, 16K 4.03 +2.7 4-D): the winner has MORE attention bits (+0.38 / +0.15 / +1.04 / +0.44) with
            K / V nearly identical (Qwen 128K: the attention bits came out of K bits and kept channels), and in 3 of 4 a HIGHER
            search / held-out loss (the loss prefers the loser); the loser fails by loops / no answer (Qwen 128K 63 loops, Llama
            16K-mid 32 loops + 13 empty, Llama 64K 34 empty) on retrieval (multikey_3 2 -> 32, multivalue 28 -> 48 / 74 -> 46),
            and at the first diverging token it still had the winner's token in its top-5 74-86% of the time (log-prob ~ -2.4):
            close calls the attention-lighter model loses. Which search wins is incidental: the pick with more attention wins.
    -> Selection-side improvements (the search stays benchmark-agnostic): (1) rank the whole budget box with a per-layer model
    fitted per MODEL and BENCHMARK (the attention price is strong for Qwen, weak for Llama -- never a fixed rule); (2) spend the
    benchmark's seed runs where the choice matters -- more candidates at the lowest budgets of each length, fewer where picks
    tie; (3) treat search-loss gaps inside the document-noise band as ties (Llama: the higher-loss pick wins more often).

284. P1/P2 -- 3-D vs 4-D WINS ARE SELECTION, NOT COVERAGE (why_grid_wins.py MODE=arms COVER=1 -> arms_cover.json; 2026-10-19;
    user: "keep analyzing where 3-D and 4-D win and suggest how to improve"; decided the same day: the search stays benchmark-
    agnostic, benchmark-awareness only in selection). The two archives share only the 520-config seed (527 / 528 of ~10.5k), yet:
      significant final-pick differences (RULER seed 0, paired 650 examples): Qwen 7 / 45 budgets (3-D 3, 4-D 4), Llama 4 / 49
      (3-D 1, 4-D 3) -- the largest at the LOW budgets (Llama 16K-mid 4.26 +6.8, 64K 5.03 -7.1; Qwen 128K 4.65 +5.7);
      9 / 11 winners have MORE attention bits than the loser (+0.2..+1.1 per layer, all layer thirds), whichever arm won
      (exceptions: Qwen 16K 4.75 -- winner more MLP; Qwen 32K 5.08 -- winner more KV);
      the winner itself was measured by the other search in 2 / 11, but the other search ALWAYS measured a config with nearly the
      same attention / MLP / eff-KV bits (max difference 0.05-0.22) in the same box, at loss rank 3-219 of ~250-360;
      final picks sit at loss rank median 2-5 (max 164) of their box (shortlist = loss top-20, then held-out + one seed).
    So both searches cover the attention-heavier allocations; the selection never reaches them because it starts from the loss
    ranking, which under-prices attention (188 / 266). Fix = selection: score EVERY measured config in the box with the
    benchmark's per-layer model (282: regret 2.90 -> 1.75), one benchmark seed among its top few + the grid pick. Search: plain
    4-D, unchanged. 283 shows the attention advantage on LongBench too, but not on HELMET@16K for Llama -> the model must be
    fitted per benchmark (selection-side), never baked into the search.

283. THE ATTENTION ADVANTAGE ON OTHER BENCHMARKS, SAME UNIT AS 221 (split_exchange.py -> split_exchange.json; 2026-10-18;
    user: "what is the y value in slide 4? what about other benchmarks?"). 221's y = OLS coefficient of the 13-task RULER score
    on mean attention (or MLP) bits, other components held fixed, / GiB per bit x 0.1 = RULER points per extra 0.1 GiB on that
    component (observational, Llama 223/72/57, Qwen 208/70/57 configs). Other benchmarks have too few configs for that fit,
    but each budget where stage 2 left the BO pick is a CONTROLLED same-memory move: chosen vs pick differ only in the weight
    split (KV identical -- checked; attention +0.03..0.14 GiB, MLP the same amount down). Score change per 0.1 GiB moved MLP ->
    attention, median over budgets (moves >= 0.03 GiB) / budgets positive:
                    RULER@16K     RULER@32K     LongBench     HELMET@16K
      Llama (6)     +1.6  5/6     +2.4  6/6     +0.4  5/6     -0.6  1/6
      Qwen  (7)     +4.0  7/7     +2.3  6/7     +1.5  7/7     +3.3  5/7
    221's attention-minus-MLP slopes at 16K: Llama +3.8, Qwen +6.7 (same sign, larger: observational, and the moves sit at
    budgets where bits are less scarce). The advantage holds on LongBench (smaller: shorter inputs, little KV pressure; paired
    196: Llama mid +0.97*, Qwen mid +1.12* / high +0.47*) and on HELMET@16K for Qwen (+7.8* low), not for Llama at 16K (re-rank
    / ICL move against it, 198); HELMET@64K final vs grid (223, not a pure split move): better at both models' low budgets.
    Per budget, paired 95% over the same examples (2026-10-19, split_exchange.py rerun; deck slide 4 recent_split_benchmarks):
    better / worse  Llama RULER@16K 3/0 of 6, RULER@32K 4/0, LongBench 2/0, HELMET@16K 0/0; Qwen 5/0 of 9, 3/0, 2/0, 5/0 --
    never significantly worse on any benchmark (median move: attention +0.5 bit, MLP -0.1 bit).

282. P2 -- SELECTION MUST USE PER-LAYER BITS, NOT AMOUNT BITS (attnmlp panel pool, offline; per budget box the config the rule
    ranks first, model fitted with that box's whole window left out; regret = RULER points lost vs the best labelled config in
    the box; 2026-10-18; user: "why can't we reflect attention / MLP bits in selecting?"). 6 cells (16 / 64 / 128K x 2 models),
    13-39 labelled configs per box:
                       Llama 16K  64K   128K | Qwen 16K  64K   128K | mean
      lowest loss        4.35   3.55  3.37  |   2.72   1.85  1.53  | 2.90
      loss + amount bits 3.86   5.46  3.45  |   2.12   1.86  2.13  | 3.15   (attention / MLP / K / V / kept: too coarse)
      loss + PER-LAYER   2.79   1.80  1.13  |   1.32   1.18  2.32  | 1.75   (attention, MLP, KV bits of each layer, 96)
    The amount-level allocation (what the current calibrated pick and finding 276's model use) does not reduce selection
    regret; the per-layer placement does (-40%, better in 5 of 6 cells; Qwen 128K worse). And it can only act on configs it
    is shown: today's shortlist is the 20 lowest-LOSS configs of the box, which already removes the placements the loss
    misprices. -> selection = per-layer model over every measured config (or the 4-D front) of the box, + one RULER seed.

281. P1/P2 -- WHERE THE SEARCH IS BIASED BY THE LOSS, AND A LEARNED PER-LAYER PRICE (attnmlp panel pool, offline; leave one iso-
    memory WINDOW out, ridge; 2026-10-18; user: "the search itself is biased if the metric does not reflect attention / MLP
    bits"). Two different biases: (a) the AMOUNT split (attention vs MLP vs KV bits) -- the 4-D search keeps each split as a
    cost axis and its picks are coverage-only, so the loss's exchange rate does not decide which splits exist; (b) the
    PLACEMENT (which layers' linears / KV get the bits) -- decided by the loss everywhere (stage-1 eps-bands, stage-2
    predicted front inside a split, the shortlist). The loss orders same-split pairs only 0.46-0.85 (mean 0.63-0.65). Leave-
    window-out pair order (all pairs / same-split), mean over 6 cells (16 / 64 / 128K x 2 models):
      loss 0.795 / 0.625 | loss + amount bits 0.828 / 0.593 | loss + layer damage (64) 0.797 / 0.601 |
      LOSS + PER-LAYER BITS (attention, MLP, KV per layer = 96) 0.862 / 0.644 (Llama 128K 0.67 -> 0.91, Qwen 16K 0.78 -> 0.93;
      same-split Llama 128K 0.46 -> 0.70, Qwen 16K 0.57 -> 0.73; worse same-split at Llama 16K 0.85 -> 0.69).
    No measured metric fixes the placement bias, but the benchmark's per-layer preference is LEARNABLE from the RULER labels
    and transfers across memory windows. Candidate (to test on real runs): feed that learned per-layer price into the search
    as a SECOND objective (predicted RULER next to the loss), so the 4-D front also keeps the placements the benchmark
    prefers -- not as a replacement objective (finding 186).

280. P1 -- ONE STAGE-2 SEARCH INSTEAD OF TWO (stage2_pal C: mx4c = 4-D MOO + a 3-D covering-radius objective; hb4c = one archive,
    every batch 25 by the 4-D MOO + 25 by the 3-D farthest-point rule; SIM_ROUNDS=x2 = the cost of the two searches; 5 paired
    random-500 archives; 2026-10-18; user: "why run both? only 4-D"). The 3-D search's 4 significant RULER wins were configs
    the 4-D search never measured (archives share only the seed) -> coverage. Length-free regret, 3-D / 4-D (mean +- sd):
                         Llama (+6.2k / 2x 12.4k)          Qwen (+6.9k / 2x 13.8k)
      cov3c @1x          0.99 +- 0.04 / 8.84               1.21 +- 0.03 / 9.25
      moo4c @1x          3.02 / 2.62 +- 0.08               2.96 / 2.78 +- 0.08
      mx4c  @1x / @2x    2.03 / 2.57  |  1.00 / 1.24       2.05 / 2.63  |  1.27 +- 0.03 / 1.59
      hb4c  @1x / @2x    1.72 / 2.59  |  0.86 / 1.24       1.75 / 2.96  |  1.10 +- 0.05 / 1.67  (n 4)
    Pre-fixed rule (one search at the cost of two is not significantly worse than cov3c@1x on 3-D AND moo4c@1x on 4-D, both
    models): hb4c PASSES (better on both, both models); mx4c ties on Llama but is worse on Qwen 3-D (1.27 vs 1.21) -> ADOPT hb4c:
    ONE 4-D-space search whose batches are half 4-D MOO picks, half 3-D farthest-point picks, run for the two searches' total
    budget; selection then chooses among its pick + the grid (278). Caveat: simulated on the measured-loss pool, not RULER.
    Plain 4-D MOO at the same 2x budget (user: "the base 2nd search would be 4-D"): 3-D 1.80 / 2.04, 4-D 1.37 / 1.63 (L / Q) --
    3-D coverage stays ~1 point worse than hb4c (0.86 / 1.08) -> the 4-D base keeps the half 3-D batch.
    Implemented: elite_search --hvi_select hb (launch_ts3.sh arm hb4*), GPU dry run OK (Qwen 4-D: 2.5M predicted-front configs,
    25 MOO + 25 picks from 112k predicted 3-D front configs per round).

279. P2 -- ATTENTION / MLP-AWARE OBJECTIVE PANEL: NO VARIANT REPLACES THE LOSS; WINS ARE CELL-SPECIFIC (pricing_match.py MODE=pool /
    MODE=panel, rescore_archive --component / --resid; 2026-10-18; user: "we never tested proxy metrics or calibration data over
    attention / MLP bits"; "find an attention / MLP-aware proxy"). Pool = every config with rotated A100 RULER (Llama 743, Qwen
    642; attention / MLP split varies at equal memory). Variants, all A100: current (gov 4K smargin last 512 @128), JSD, CE,
    narrativeqa, qmsum, gov 8K, whole document (last 4000), + measured internal signals: attention / MLP sublayer-output damage vs
    the all-4-bit reference, residual-stream error (final, per-sublayer increments). Same-budget pair order vs RULER (gap > 2),
    current -> best variant [window-bootstrap 95% CI of the difference]: Llama 16K 0.90 -> none better; 32K 0.70 -> CE 0.78
    [+0.03,+0.13]*, MLP damage 0.75*; 64K 0.81 -> MLP damage 0.84 [+0.00,+0.06]*; 128K 0.67 -> whole document 0.77 (n.s.);
    Qwen 16K 0.78 -> ATTENTION DAMAGE 0.91 [+0.03,+0.28]*, qmsum 0.82*, MLP damage 0.82*; 32K 0.84 -> qmsum 0.87 (n.s.); 64K 0.79
    -> none (7 variants significantly worse); 128K 0.82 -> whole document 0.88 [+0.01,+0.11]*. Every variant is significantly
    WORSE somewhere; residual-stream increments are useless (pair order 0.27-0.48). Pre-fixed rule (beat the current loss in
    most cells, never significantly worse) -> NO replacement. In the SELECTION model (LOO ridge, cubic log memory + log loss +
    ...), mean pair order over the 8 cells: loss 0.766, + bit counts 0.810, + measured damage 0.711, + bits + damage 0.792 --
    the bit counts already carry what the damage signals add. So the attention / MLP price is best learned per model x length
    at selection from bit counts (the adopted rule), not measured into the search objective. gov 16K and wikitext2 (done
    later): never significantly better, significantly worse in 1 / 3 Qwen cells.

278. P2 -- LLAMA STAGE 2 COMPLETE; THE SELECTION RULE IS ADOPTED (2026-10-18). Llama (stride-128 KV set, fixed predictor, A100),
    final rule vs split grid, better / worse: 3-D cov3_s128 16K 2/1, mid 2/1, 32K 2/0, 64K 1/0, 128K 2/0 = 9/2 of 49; 4-D
    moo4_s128 3/1, 2/1, 2/0, 0/0, 3/0 = 10/2 of 49 (128K 5.52: 25.4 vs grid 9.9; both arms' losses are seed-1 selection
    noise at 16K 5.78 and mid 4.62). Replay over all 80 budgets where the 3-D and 4-D picks differ (36 Qwen, 44 Llama),
    seed 0 = truth: 3-D only regret 0.57 (significant loser picked 7/11), 4-D only 0.49 (4/11), seed 1 0.23 (1/11), model
    0.39 (2/11), MODEL + SEED 1 0.20 (max 1.4, 0/11), oracle 0. Pre-fixed confirmation on Llama 64K / 128K: model + seed 1
    regret 0.10 / 0.49 vs 3-D 0.29 / 0.55 and 4-D 1.01 / 0.62, no significant loser -> PASS -> ADOPTED: the final choice
    per (length, budget) = the stage-2 pick(s) + the split-grid pick, chosen by the precision-weighted combination of the
    allocation / held-out model and one RULER seed. (Whether one 4-D search replaces both: sim mx4c, sel_mx_jobs.txt.)

277. P2 -- WHY NO NEW SEARCH OBJECTIVE FIXES IT, AND WHERE THE FIX GOES (2026-10-17; user: "why can't we solve the search-metric
    problem? key-token is known not to work"). The record: token-level / key-token (121b), needle (134, 186), recall (166-168),
    wt2 / nqa / gov16k / hard recall (171-179), cheap variants (184), documents (222, 226, 266) -- every replacement either
    prices one task family and loses another, or is exploited by the 10k-eval search (186: +3-20% on its own probe, worse
    RULER), or is chosen by noise (184). RULER's price of a bit is model- AND length-specific (183: K bits -0.42 Llama vs
    +0.56 Qwen), which no fixed per-token loss on fixed text reproduces. Offline check on every RULER-labelled set
    (labset, seed-1 labels, same-budget pairs with a > 2-pt RULER gap; LOO ridge with a cubic in log memory):
                      raw loss   loss model   allocation model   allocation + loss
      Llama 16K / 64K / 128K   0.79 / 0.90 / 0.98   same   0.55 / 0.72 / 0.89   0.66 / 0.77 / 0.96
      Qwen  16K / 64K / 128K   0.58 / 0.87 / 0.80   0.52 / 0.81 / 0.80   0.91 / 0.79 / 0.82   0.88 / 0.96 / 0.90
    (pair-order accuracy). The loss ranks LARGE gaps well on Llama; Qwen 16K is where it fails (0.58) and allocation pricing
    fixes it (0.88). So the loss stays the search objective (it is what the 4-D front is built on, and the 4-D front keeps
    the best-loss config of every attention / MLP / KV split -- that is why 4-D can win); the cross-split choice is made at
    selection by a per-model, per-length learned pricing used only when it beats the loss on held-out labelled pairs (the
    existing gate of 209) and combined with one seed (276). Next: replace the loss top-20 shortlist by the 4-D front inside
    each memory box (all splits represented), then gate + model + seed 1.

276. P2 -- WHERE 3-D / 4-D WIN AND HOW TO PICK (why_grid_wins.py MODE=arms, replay; Qwen all lengths + Llama 16K / mid / 32K;
    2026-10-17; user: "where do 3-D or 4-D win, and how can we get the best?"). 63 budgets where the two final picks differ, 9
    significant: 3-D 3 (all Qwen: 16K 4.75, mid 4.48, 32K 4.64), 4-D 6 (Qwen 16K 4.03 / 5.12, 32K 5.08, 128K 4.65; Llama mid 4.26
    -6.8, mid 5.69 -1.0). No length favours one space; the low-budget band leans 4-D (mean gap -0.64, 3-D 2 / 4-D 3 of 22),
    mid / high ~0. The reason is the allocation, not the search: the winner has more attention-W bits at 7/9 (standardised
    ridge weight on the attention gap +0.80, next K kept +0.39, held-out loss +0.45, MLP +0.28); at low budgets the loser's
    attention is starved (2.60-2.66 bits) -> repetition loops and wrong values; at high budgets Llama's 3-D picks spend on
    K/V (4.00/4.00) while 4-D spends on attention (3.99) at the same memory. Loss misranks these pairs (Llama: the winner has
    the HIGHER search loss at 2/2; rank corr. of the RULER gap with the search-loss gap +0.45). Replay of choice rules over
    the 63 budgets (seed 0 = truth), mean RULER / regret / significant loser picked: 3-D only 79.17 / 0.61 / 6 of 9, 4-D only
    79.39 / 0.40 / 3, seed 1 79.56 / 0.23 / 1, more attention bits 79.47 / 0.31 / 2, model LOO 79.43 / 0.36 / 1, MODEL + SEED 1
    (precision-weighted ridge prediction and seed-1 difference) 79.61 / 0.17 (max 1.4, vs 6.8) / 0, oracle 79.78. DECISION
    (provisional, rule fixed now): final selection = both spaces' picks (+ grid), chosen by model + seed 1; confirm on Llama 64K /
    128K when judged (adopt if its regret <= both single-space rules there and it picks no significant loser). Figures
    recent_49_arms_why_{Qwen2.5,Llama}.png, recent_50_arms_pick.png.

275. P2 -- WHY THE 3-D AND 4-D PICKS DIFFER ON RULER: ATTENTION BITS, INVISIBLE TO THE LOSS (cpu_jobs/actquant_twin/why_grid_wins.py
    MODE=arms, per-example generations + top-5 logits; Qwen, 45 judged budgets; 2026-10-17; user: "analyze with generated tokens,
    logits, everything"). Same pick at 9, different at 36 (7 significant: 3-D better 3, 4-D better 4). Same memory (+-0.5%), the
    picks differ mainly in how weight bits are split: rank corr. of the RULER gap with the attention-bit gap +0.54 (p < .01, n 36),
    MLP bits -0.32, K / V bits and kept channels ~0; at the significant budgets the winner has more attention bits at 5/7 (3.66
    vs 3.36). The objective does not see it: rank corr. with the search-loss gap -0.07, held-out-loss gap -0.03 (winner lower
    loss at 3/7). Not noise: seed 1 puts the same pick ahead at 6/7 significant budgets (+2.2 pts). Generations of the flipped
    examples: the worse pick fails more by partial answers (285 vs 239), repetition loops (82 vs 21; 63 at 128K 4.65 where the
    3-D pick has 2.66 attention bits vs 3.70), wrong value of the right shape (78 vs 45) and QA misses (68 vs 32); corrupted
    copies of the right answer are rare (21 vs 12). Tasks: hotpot QA +5.7, multikey_3 +5.1, squad +4.6, cwe +3.1. Logits: the
    answers diverge at the 1st-2nd generated token; the winner's token is in the loser's top-5 90% of the time (median prob
    0.12, loser's margin 0.88) -- near-ties, not confident errors; wrong answers have low min margins (0.32-0.36 vs 0.84-1.10).
    Replay: choosing between the two picks by seed 1 per budget gives 76.54 mean RULER vs 76.22 (3-D) / 76.40 (4-D), oracle
    76.87, and picks the seed-0 winner at 6/7 significant budgets -> candidate rule: union of both arms' picks at the final
    seed-1 choice (one extra seed-1 run per budget). Figure: visualize/fig/recent_49_arms_why_Qwen2.5.png.

274. P2 -- QWEN 3-D vs 4-D STAGE 2: BOTH NEVER LOSE TO THE GRID; HEAD-TO-HEAD MOSTLY TIES (RULER seed 0, final rule, paired
    95% per budget; 2026-10-17). vs split grid, better / worse of 45 budgets: 3-D cov3_reg 9 / 0, 4-D moo4_reg 7 / 0 (16K 3/0,
    mid 0/0, 32K 1/0, 64K 0/0, 128K 3/0: 4.65 +5.9*, 4.96 +4.2*, 5.56 +3.7*). Direct 3-D vs 4-D: 3-D better 3, 4-D better 6
    of 45 (same pick at 8); 4-D's wins sit at low budgets (16K 4.03 -2.7, 4.57, 5.12; 32K 4.35, 5.08; 128K 4.65 -5.7 = 32.1
    vs 37.8), 3-D's at 16K 4.75, mid 4.48, 32K 4.64. DECISION RULE (fixed now, before Llama): the stage-2 space with more
    significant paired wins over the other, summed over Llama + Qwen; tie -> 3-D (50-130k-config fronts vs 2-3M, cheaper
    selection). Qwen alone: 4-D +3. Llama cov3_s128 / moo4_s128 running (A100, fixed predictor).

273. P2 -- QWEN STAGE 2 (3-D, covering-radius selection, regret documents) NEVER LOSES TO THE SPLIT GRID AT ANY LENGTH
    (RULER seed 0, final rule 'one seed+grid', paired 95% CI per budget; 2026-10-17). cov3_reg vs split grid, better / worse:
    16K 3 / 0 of 9 (4.03 +2.9*, 4.75 +1.5*, 4.93 +2.2*), 16K midpoints 2 / 0 of 8, 32K 1 / 0 of 10, 64K 0 / 0 of 9 (three
    lowest budgets fell back to the grid pick; the arm's own picks there -1.6 [-3.2, +0.0]), 128K 3 / 0 of 9 (4.96 +3.9*,
    5.87 +3.0*, 6.78 +1.9*) -> 9 better / 0 worse of 45 budgets: meets the success criterion on Qwen. The grid fallback is
    what protects 64K low budgets (search objective at 4K documents under-prices long-context needs there). 4-D arm
    (moo4_reg, MOO selection) so far: 16K 3 / 0 of 9 (4.03 +5.6*), 32K 1 / 0 of 10; 16K mid / 64K / 128K running.
    Caveat: both Qwen arms ran with the older predictor (fp32 fit, n-term tables; 270-271); Llama arms use the fixed one.

272. P1 -- DO NOT WIDEN THE EPS BAND (widening probe, stage2_pal W -> measured on A100 -> stage2_pal V; 2026-10-16; user:
    "should we increase epsilon to fill the empty part?"). Candidates = the WHOLE stage-1 archives; block SE GP on 10k measured
    products; exact 4-D predicted front of the widened product (Llama 996k / Qwen 1.13M configs, 79% use an out-of-band member).
    150 out-of-band + 150 in-band (control) predicted-front configs measured on the arms' protocol. Rule fixed before measuring:
    widen if out-of-band probes land on the measured 4-D front at least as often as in-band ones. On the measured front:
    Llama out 52.0% (Wilson 44-60) vs in 86.0% (80-91), Qwen 50.0% (42-58) vs 89.3% (83-93); out - in -34 / -39 pts
    (bootstrap 95% -43..-24 / -49..-30) -> KEEP eps = 10% on both. Why: the GP is optimistic off-band (measured - predicted
    +0.129 / +0.137 log, sd 0.09 / 0.14, vs +0.031 / +0.027 in-band) -- out-of-band members are extrapolation. Even the
    out-of-band probes that land on the front barely move it (0.2-0.3% of orthant budgets improved, mean loss -0.005..-0.008%).
    With 269 (narrowing hurts), 10% stays; the empty eff_kv 3-4 / attention-heavy areas are not filled by widening.

271. P1 -- THE FP32 HYPER-PARAMETER FIT HURTS QWEN'S SEARCH; SAMPLED FACILITY LOCATION LOSES (stage2_pal C, 5 paired archives,
    2026-10-16). Exact FL with the fp32 GP fit vs the same with fp64: Llama 2.24 vs 2.17 (n.s.), Qwen 2.01 vs 1.69 3-D regret
    (+0.32*), 4-D 2.39 vs 1.85 (+0.54*) -- although single-fit held-out errors were identical (268). Single fits do not show
    what a whole search accumulates. -> fp64 is the default again (on A100s it is cheap); the Qwen cov3_reg / moo4_reg arms
    ran with fp32 fits AND the old imprecise tables (270). FL with sampled candidates or a sampled demand sum (S = 500 /
    2,000) vs exact FL, same fp32 code: Llama +0.08..+0.31, Qwen +0.32..+0.47 3-D regret -> sampling loses most of FL's gain;
    fp64 rerun (all methods fp64, 4-D, +6.2k / 6.9k): demand-sample FL vs MOO Llama -0.51 / -0.63* (better), Qwen +0.20* / +0.07
    (3-D regret) and +0.42* / +0.47* (4-D, WORSE). Exact FL beats MOO on both (-0.81* / -0.58*) but costs |E|^2 per pick
    and real 4-D predicted fronts hold 2-3M configs (one config per distinct cost tuple, so no exact aggregation).
    DECISION: real 4-D arms keep MOO (best rule that runs at that scale on both models); 3-D keeps radius-only (ties FL).

270. P1 -- FASTER AND MORE ACCURATE WHOLE-PRODUCT SCORING (tests/test_fast_front.py, RTX 6000 Ada; 2026-10-16; user: "make the
    predictor faster"). The KV-member tables regrouped over the DISTINCT attention / MLP members of the training products
    (Qwen, n = 10,493 -> 1,055 x 1,105): all 2,898 tables 37.2 s -> 5.0 s; exact front 4-D 39.1 -> 6.5 s, 3-D 41.5 -> 10.3 s.
    Against a float64 reference of the same posterior mean: old single-precision tables max error 8.3e-3 -- ABOVE the GP
    noise sd (0.0060) -- new 4.5e-4 (the n-term sum with large GP weights cancelled badly in float32; the regrouped sum does
    not). Old fronts were partly set by rounding (4-D 1.9M of 2.5M configs differ between the two). New tables are the
    default (GP_DISTINCT); the earlier sorted 3-D sweep was slower (random gathers) and is not used. Qwen cov3_reg / moo4_reg
    ran with the old tables.

269. P1 -- SEED, EPS BAND, FACILITY LOCATION (stage2_pal C, GPU; 2026-10-15). Llama / Qwen length-free regret at EQUAL total
    evaluations (~6.7k), current-design MOO-4D selection: inherited seed (3.7k / 4.4k configs) 1.60 / 1.50 vs grid 512 + 8
    end points 0.97 / 0.80 vs random 492 + 8 end points 1.03 / 0.82 -> a 500-config seed beats the inherited archive; grid =
    random (kept: grid). Eps band, candidates restricted to 5 / 7.5 / 10% (reference = the whole pool): Llama 3.92 / 3.53
    / 2.99, Qwen 2.55 / 2.42 / 2.27 -> narrowing hurts, keep 10% (widening: probe below). FACILITY LOCATION (greedy on the
    SUM of log-cost distances of the predicted-front configs to the nearest archive-front point or pick; submodular):
    Llama, 5 paired archives, +6200: 4-D 3-D-regret 2.17 vs MOO 2.99 vs radius 3.22, 4-D-regret 2.36 vs 2.55 / 2.69, IGD
    0.0084 vs 0.0107 / 0.0112; 3-D 0.99 vs radius 0.99 vs MOO 1.11 -> best in 4-D by far, tied best in 3-D: one rule for
    both spaces (Qwen pending). Real 4-D fronts hold ~2-3M configs (|E|^2 per pick) -> needs a scalable form before arms.

268. P1 -- PREDICTOR TIME (stage2_pal T on an A5000; test_lowrank_table.py; 2026-10-15). GP hyper-parameter search in fp32
    (posterior solve fp64): held-out error IDENTICAL to 4 decimals at n = 4k / 8k / 12k on both models, 20-60x faster
    (n = 12k: 482-564 s -> 17-27 s cold, 8-9 s warm); end-to-end simulation identical (cov4 rep 0: regret 2.14 / 1.05 vs
    2.13 / 1.03) and 12x faster -> fp32 is now the default (GP_FIT_DTYPE). Hyper-parameters on a 2,000 subset: +1.3%
    error -> not adopted. Low-rank KV tables at an entry-error bound of 1e-3 x noise sd: rank = full (2158 / 2158) -> no
    gain, stays off. Exact predicted front on real data: 1.80M / 1.93M configs at n = 4k / 10k, 10 / 22 s on an A6000.

267. P2 -- THE SCORING WINDOW, NOT THE MODEL, FLATTENS LLAMA'S KV LOSS (rescore_archive --stride/--last_tokens, kvwin test;
    2026-10-15; user: "different objectives per model?", "just use a larger stride"). The same KV eps members, best smargin
    per eff_kv band 1.5-2 / 2-2.5 / 2.5-3 / 3-3.5 / 3.5-4 / 4-4.5:
      Llama own  (last 128, stride 32)   .380 .329 .308 .310 .307 .305   flat from 2.5 bits
      Llama      (last 512, stride 128)  .647 .502 .370 .341 .328 .292   keeps falling to 4.5 bits
      Qwen  own  (last 512, stride 128)  .507 .404 .347 .309 .296 .286
      Qwen       (last 128, stride 32)   .437 .371 .336 .308 .297 .293   flattens at 4 bits
    The short window compresses the KV axis; under Qwen's window Llama's loss sees KV precision up to 4+ bits. Llama KV
    stage-1 search re-run with stride 128 / last 512 (job 1153886). Whether RULER agrees above 3 bits: 1153754-71.

266. P2 -- THE SEARCH LOSS PRICES ATTENTION BITS BELOW RULER, WHATEVER THE DOCUMENTS (irt_docs.py lean, job 1153590;
    2026-10-15; user: "does the loss lean to MLP?"). Within-memory standardized coefficients (cubic in log memory removed)
    of attention / MLP weight bits for RULER and for -log loss of each document set (4K bank); attn/MLP = their ratio:
                    Llama 16K / 64K / 128K            Qwen 16K / 64K / 128K
      RULER         (+1.13/+1.50) 0.75 / 0.56 / 4.20  1.03 / 0.63 / +0.66 vs -0.36
      docs 0-7      (-0.78/-1.46)      / 0.57 / 1.23  0.81 / 0.53 / +0.24 vs -0.79
      entropy mix   (-0.47/-1.02)      / 0.53 / 1.23  0.83 / 0.56 / +0.18 vs -0.93
      regret-16     (-0.57/-1.18)      / 0.53 / 1.32  0.82 / 0.56 / +0.17 vs -1.07
    In 4 of the 5 readable cells the loss pays relatively less for an attention bit than RULER (Llama 128K 1.3 vs 4.2;
    Qwen 16K 0.82 vs 1.03, 64K 0.56 vs 0.63, 128K attention +0.17 vs +0.66 with MLP the other way); Llama 64K equal; Llama
    16K signs unstable (collinear features at fixed memory). Choosing documents does not change it (all sets alike): the
    lean is in WHAT next-token loss on prose measures, not in which prose -- consistent with 188 / 240. Hence the
    attention / MLP split stays separate in the search (stage-1 group fronts, 4-D stage 2) so the attention-richer
    variants exist, and the benchmark preference enters at selection.

265. P1 -- NO CELLS: THE EXACT PREDICTED FRONT + INDEX-ENCODED SUBSET SEARCH (elite_search --hvi_pool exact; GPU dry runs
    1151781 / 1152601-30, fake evaluator; stage2_pal.py S, job 1151677; idx_subset_test.py; 2026-10-15; user: "why do we use
    cells? we don't need them as in the 1st stage", "why did you add things not in the 1st stage?"). The cells (50 best per
    cost cell) were a leftover of the HVI quadrature. Now: one dominance sweep over the whole eps product (cost groups by
    dense rank, cummin along the cost axes, running minimum over eff_kv) gives the EXACT predicted new front -- round 1:
    4-D 3.16M configs, 3-D 129k; GP fit + full scoring + sweep 23-25 s. Selecting 50 of 129k with an |E|-long binary mask
    took 2,433 s per round -> the same subset problem stored as 50 member indices with stage 1's operators in index form,
    population evaluated at once on the GPU: 3-D 3 s, 4-D 47 s per round. pymoo's default convergence fired at ~57
    generations everywhere -> stage 1's 60 generations, explicit.
    SUBSET-SEARCH CONFIGURATION (S, real instance, binary form; worst objective / best any configuration found):
      greedy farthest-point alone  1.07 / 1.07     NSGA-II 60 gen random init (stage 1)  1.50 / 1.80
      NSGA-II 60 gen, greedy seed  1.36 / 1.27     NSGA-II 1,000 gen, greedy seed          1.44 / 1.07
    The covering radius never improves on the greedy seed's; the GA only trades it for slightly lower gap stds, and the
    rank-Chebyshev finalist gives up 30-40% of covering radius for ~1-3% in gap std. Pool simulation agrees: covering radius
    alone over the predicted front had the lowest length-free regret of every rule (0.80 / 0.98 vs MOO 1.00 / 1.23).
    DECISION (user 2026-10-15: "just use covering-radius farthest sampling"): selection = the greedy farthest-point subset
    of the exact predicted front (log-cost space, from the archive front) -- elite_search --hvi_select cov. No GA, no
    gap-std objectives, no finalist rule. Arms cov4_reg / cov3_reg (regret-16 documents, grid seed 520); the moo*_reg arms
    were cancelled before starting. Paired MOO vs radius-only simulation (1153401-20) kept as the record.
    PAIRED TEST (stage2_pal C UNIVERSE=all, identical SE GP / eligibility / log-cost radius, only the selection differs; initial
    archive 8 end points + 492 random, 5 different archives; Llama complete, paired t 95% CI, cov - moo, +6200 evals):
      3-D  3-D regret -0.118 [-0.152,-0.084]*  4-D regret -0.06 n.s.  IGD -0.00026*  recall +0.022*   -> radius-only BETTER
      4-D  3-D regret +0.236 [+0.117,+0.355]*  4-D regret +0.142 [-0.10,+0.38]  IGD +0.00052*  recall -0.014*  -> WORSE
      (at +3000 the same signs, 4-D: 3-D regret +0.71*, 4-D regret +0.30*)
    In 4-D the farthest-point rule spends picks on isolated corners of a very large predicted front (24k+ configs); the
    per-axis gap-std objectives spread the batch along each cost axis instead. Pre-set rule (radius-only adopted only if
    not significantly worse on either regret) -> passes in 3-D, FAILS in 4-D (Qwen pending).

264. P1 -- THE EPS-BAND (rescore_archive --eps_rel 0.10, hand-set) IS BINDING (stage2_pal.py P, job 1151739; 2026-10-15; user:
    "what is heuristic in the 2nd search?"). Stage-1 gap of each part = stage-1 loss / stage-1 front at its cost - 1, for
    the parts of the MEASURED stage-2 fronts (~100k products of every arm):
                               attention p90 / share > 8%     MLP              KV
      Llama all eps members     7.3 / .07                      7.4 / .07        6.8 / .05
            3-D front parts     9.6 / .26                      4.5 / .02        8.3 / .12
            4-D front parts     9.5 / .19                      4.7 / .02        7.6 / .09
      Qwen  all eps members     6.0 / .04                      6.8 / .05        7.6 / .08
            3-D front parts     8.9 / .14                      5.7 / .04        5.6 / .03
    Front ATTENTION parts pile up at the band edge (26% / 14% in the outer 2 points vs 7% / 4% of the members): the
    stage-1 attention loss (searched with MLP at 4 bits) ranks members poorly for the product, so the 10% edge truncates
    the attention axis; shrinking to 5% would keep only 43-60% of the front's parts. The whole stage-1 archive (no band)
    is only x1.6 / x1.3 / x1.4 members per part (Llama 4,035 x 4,129 x 2,922 = 4.9e10, x2.9 the product): the exact GP
    scoring stays ~1 min per round. Proposal: no band (every stage-1-measured member) -- removes the constant.

263. P2 -- SEARCH DOCUMENTS CHOSEN BY RULER REGRET (irt_docs.py regret, job 1151725; 2026-10-15; user: "can we just consider
    regret in doc sampling?", "entropy mix is heuristic"). Greedy + 1-swap selection of 16 of documents 24-127 minimising
    the in-box RULER regret at 16K / 64K / 128K jointly on half the labelled configs (4K bank), scored on the other half,
    20 splits, vs the entropy mix (Nadeau-Bengio CI):
                         Llama 16K / 64K / 128K        Qwen 16K / 64K / 128K
      entropy mix 16     0.67 / 0.93 / 0.70            1.42 / 1.09 / 1.06
      regret-16          0.87 / 0.90 / 0.52            1.35 / 1.32 / 1.02      (no cell significant: +0.20 .. -0.18)
      random 16          1.00 / 0.93 / 0.60            1.48 / 1.46 / 1.52
      all 104            0.85 / 0.83 / 0.64            1.47 / 1.52 / 1.16
    No document set differs significantly from any other at these label counts (even random 16). Rule fixed before the
    run (replace the entropy mix if worse in no cell) -> PASSES: search documents = regret-16 selected on ALL labelled
    configs (job 1151806), the only rule that targets the quantity the documents are for, with no hand-set split.

262. P2 -- SEARCH DOCUMENTS WITHOUT HEURISTICS: GREEDY FIDELITY WITH A SIGNIFICANCE STOP FAILS (irt_docs.py, job 1151661;
    2026-10-15; user: "how should we select search docs not heuristically?"). Label-free forward selection: add the bank
    document that most raises the in-memory-box Kendall tau between the subset mean and the full 128-document mean on the
    TRAINING configs; stop when the mean gain over boxes is within 1.96 SE. 20 half-splits, scored on held-out configs:
                       Llama fidelity tau / RULER regret in box      Qwen
      greedy-auto      .730 / 1.25  (stops at 2.5 docs, 1-4)         .766 / 1.42  (2.2 docs, 1-5)
      random-8         .796 / 1.01                                    .856 / 1.46
      random-16        .862 / 0.87                                    .892 / 1.45
      IRT-16           .880 / 0.89                                    .894 / 1.48
      all 128         1.000 / 0.77                                   1.000 / 1.50
      RULER-sup. 16    .763 / 0.73                                    .772 / 0.93   (16K labels; does not transfer, 224)
    The stop fires after 2-5 documents because one document's gain is noisy across 12 boxes; even without it, fidelity to
    the bank mean is the wrong target -- random sampling already matches IRT, and fidelity does not buy RULER regret
    (all 128 is no better than random-16 on Qwen). NO-GO. What is left without labels: a random sample of the bank (no
    assumptions) or the entropy mix (finding 234: 2 wins / 0 losses vs random-16 on in-box RULER rho; 252: narrow pass on
    held-out documents); its counts (16 = 12 low + 4 high entropy) are global constants, the same for every model.
    Kept: the entropy mix (the only label-free rule with held-out evidence over random).

261. STAGE-2 DESIGN AS OF 2026-10-15 (user: "only coverage in the selection phase", "MOO over each axis' std of gaps and the
    covering radius", "Chebyshev might be good", "run the 2nd-stage search with the current design").
      candidates   the fixed stage-1 eps-set product, nothing outside it; stage-1 losses only define the eps-sets
      predictor    GP on the per-layer GENOME with a squared-exponential kernel that factorises over the attention / MLP / KV gene
                   blocks (not additive); hyper-parameters by marginal likelihood; EVERY eps-product config scored every round
                   by one matrix product per KV member (finding 260: held-out error .0179 / .0171 at n=4k vs the cubic RBF's
                   .0197 / .0174; reverts to the mean far from the data)
      eligibility  quality enters ONCE: the predicted new Pareto front -- beats every no-costlier archive point by more than the
                   archive (no margin, as stage 1) and no other candidate is predicted to dominate it
      selection    COVERAGE ONLY: NSGA-II over 50-config subsets (stage 1's GA operators), objectives = std of the gaps along
                   each cost axis (raw units; attention / MLP / eff_kv in 4-D, wbits / eff_kv in 3-D -- stage 1's SubsetProblem
                   criterion per axis; scale-free) + covering radius in LOG-cost space (relative distances: no axis
                   normalisation at all); NSGA-II seeded with the greedy farthest-point subset and run to pymoo's convergence
                   criterion (|E| binary variables can be thousands); finalist = RANK Chebyshev (user: "use Rank Chebyshev"):
                   each finalist's objectives replaced by their ranks among the finalists, smallest worst rank, ties by rank
                   sum -- no normalisation, no scale
      GP init      round 1: lengthscales at the median pairwise genome distance of each block, signal sd = sd(y), noise =
                   0.1 sd(y); every later round warm-starts L-BFGS from the previous round's hyper-parameters (user: "use the
                   previous iteration's GP as the current init")
      KV genes     stage 1's encoding (one (bits, group) option index per K / V per layer + pruned dims): held-out error equal
                   to the (bits, log2 group) split and to one-hot (stage2_pal.py I ENC=stage1 / effbits / onehot, n=4k:
                   Llama .0179 / .0178 / .0181, Qwen .0167 / .0167 / .0170; n=8k Llama .0163 / .0162 / .0163, Qwen .0139 / .0142 / .0137)
      stop         NONE (user: "we didn't use such things in the 1st stage"): like stage 1, the predicted front is taken with no
                   eligibility margin and the run uses its fixed budget (50 x 200); --hvi_margin noise keeps the margin / stop
                   variant for reference
      seed         the GP needs initial data (stage 1: n_doe = 100 = boundary anchors + random fill). Stage 2 still starts from
                   the INHERITED archive (split grid + gf3 product, 3,728 / 4,544 configs measured for earlier experiments,
                   rescored on the search documents = 37-45% extra evaluations, and it contains the grid baseline's own
                   configs). Test (stage2_pal.py C moo4cg3, STAGE2_SEED=doe|doecov, jobs 1151708-10): 100-config DOE (27
                   min/mid/max anchors + random or farthest-point fill) given the saved evaluations vs the inherited seed, at
                   equal TOTAL evaluations. Rule fixed now: DOE replaces the inherited seed if its length-free regret is no
                   worse on both models (it removes an ad-hoc component at equal cost).
      why it differs from stage 1: stage 1's 2-D space (loss + one cost) makes its SubsetProblem the whole coverage criterion
      and its genome space cannot be enumerated (NSGA-II proposes candidates); stage 2 has several cost axes (per-axis spacing
      misses joint gaps -> covering radius added) and a finite product the predictor scores exactly.
    Real arms (entropy-mix documents, 50 x 200, no stop): moo4_ent (4-D) and moo3_ent (3-D), launch_ts3.sh, masters 1151580 /
    84 / 88 / 92 (load this code at start) -> held-out docs 16-23 per budget, then RULER selection at 16/32/64/128K vs the split grid
    and the MCKP / grid-only baselines. Pool-simulation comparison of every selection rule (HVI, PSI, covering radius, std of
    gaps, MOO 3-D / 4-D, coverage-only MOO, k-means, ts3) with length-free regret, IGD and front recall + pick figures:
    pool_picks/.

259. THE PREDICTOR WAS THE PROBLEM: A GENOME RBF + DETERMINISTIC HVI SELECTION HALVES THE REGRET AND STOPS BY ITSELF AT ~2,000
    EVALUATIONS (stage2_pal.py G / C; 2026-10-15; user: "why don't we just use RBF or other predictors with GENOME input?", "you
    again focused on additive things", "select considering coverage and predicted loss over the current archive's front").
    (G) held-out products (2,000 of the ~100k measured eps-product configs), training n from the rest:
                      Llama resid sd / low-wbits third / in-box tau 16K, 128K      Qwen
      composition n=4k     .0479 / .0457 / .745, .817                         .0343 / .0392 / .819, .828
      genome RBF  n=4k     .0197 / .0201 / .869, .898                         .0174 / .0213 / .908, .907
      composition n=12k    .0390 / .0390 / .782, .839                         .0309 / .0372 / .844, .847
      genome RBF  n=12k    .0164 / .0163 / .891, .914                         .0134 / .0140 / .920, .920
    (genome + stage-1 losses: no better than genome alone; composition + genome residual: slightly worse.) The genome RBF
    (stage 1's own predictor) has 2.4x smaller error, ranks better inside every memory box, and does NOT degrade in the
    low-bit third. CORRECTION of 248: the composition model's residual (~3%) was MODEL error, not unpredictable document
    noise -- the genome explains most of it. Every "deterministic rule loses" result (249-256) was a result of that model.
    (C) pool simulation, mean regret over 16/32/64/128K (deterministic, so seeds coincide):
      HVI (3-D) + composition model   Llama 1.54, Qwen 1.42 (3000)   -- the old model, deterministic: poor (EHVI with its flat sigma: 2.11 / 1.45)
      ts3 alternating + composition   Llama 1.16, Qwen 1.03 (3000)   -- the adopted random-budget rule
      HVI (3-D) + GENOME RBF          Llama 0.68 (16K .64 32K .68 64K .70 128K .71), STOPS at 1,950 evals
                                      Qwen  0.64 (16K .76 32K .71 64K .59 128K .52), stops at 2,200 evals
    Better than ts3 at every length for both models with ~2/3 of the evaluations; it stops when no candidate is predicted to
    improve any budget by more than the 1% tie -- the stop rule the held-out curve asked for (251: ~2,500). DECISION:
    stage-2 predictor = genome RBF; selection = greedy HVI over the current archive front with Kriging-believer fantasy;
    random sampling only GENERATES candidates (eps product). 4-D HVI (attention, MLP, eff_kv costs; finding 258) under test
    (job 1150674), then the real arm. ARD GP on the genome (job 1150628): n=1000 resid sd .114, z sd 1.96 -- worse so far.
    FOLLOW-UPS (same day): (i) ARD GP on the genome (Matern-3/2, 415 lengthscales, predictor/ard_gp.py), held-out resid sd
    n=1k/2k/4k: Llama .114/.076/.042, Qwen .107/.120/.078 (RBF .036/-/.020 and .025/-/.017); z sd ~1.9 (over-confident),
    Spearman(sd, |err|) +0.2-0.27 (some signal), 300 s at n=4k -> NOT adopted; the RBF is the predictor. (ii) 4-D HVI with the
    genome RBF (pool sim): loss regret Llama 1.55 / Qwen 1.53, stopping at 1,300 / 1,400 evaluations -- the split coverage costs
    ~0.9 regret points on the LOSS metric (vs 0.68 / 0.64 in 3-D); its benchmark value (258) is untested -> both run for real.
    (iii) Dry run of the real search: random eps triples far from every measured genome made the RBF extrapolate (17.7M
    "improvers", hypervolume 7.6e24). Generation now stays where the RBF interpolates: one-part swaps of the measured 3-D
    front + random triples of eps members that already occur in a measured product; predictions below the best measured value
    by more than the measured range are dropped; lazy greedy from upper bounds (47 s per round). Real arms (entropy-mix
    documents, stop rule): hvi3_ent (3-D) and hvi4_ent (4-D), masters 1150766 / 1150770 / 1150774 / 1150778 -> held-out docs
    16-23 per budget, then RULER selection (the benchmark decides 3-D vs 4-D).

258. 3-D OR 4-D? THE BENCHMARK'S CHOICES SIT OFF THE 3-D LOSS FRONT, IN ATTENTION-HEAVIER SPLITS (2026-10-15; user: "should we keep
    using the 3-D space or the 4-D (attention, MLP, KV, loss) space?", "just use the genome only"). For every judged budget
    (ts3_ent selection, RULER seed 0; 49 Llama / 45 Qwen budgets) the FINAL pick (RULER seed 1 among objective / calibrated /
    grid picks) vs the LOSS-BEST pick of the same shortlist (= what the 3-D (loss, wbits, eff_kv) front keeps):
      Llama  the final pick IS the loss-best pick in 59% of budgets; where not (20): attention-heavier in 65% (mean +0.16
             attention-minus-MLP bits), RULER +1.3 pts mean / +0.9 median / +7.6 max over the loss-best pick
      Qwen   44%; where not (25): attention-heavier in 76% (+0.28 bits), RULER +1.6 mean / +1.0 median / +5.5 max
    So in about half the budgets the benchmark prefers a config the 3-D loss front would NOT contain -- the same split at
    equal wbits with slightly worse loss (finding 240's "objective misprices attention"). Finding 248's argument (memory sees
    only wbits) is right for LOSS-optimal deployment; it is wrong for the benchmark goal: a 3-D selection gives such configs
    zero value and, once selection is deterministic (HVI), would stop measuring them. DECISION: the search keeps the 4-D
    space (loss, attention bits, MLP bits, eff_kv) for coverage -- the archive must hold split variants near the loss front;
    which one wins stays the selection's job (calibrated model + one RULER seed). The pool simulation's loss regret cannot
    show this (it rewards loss only), so 4-D vs 3-D selection is judged by the real arm on the benchmark.

257. ts3 MUST SEARCH THE eps-SET PRODUCT, NOT ONLY THE FRONTS' PRODUCT (2026-10-15; user: "exploration is allowed; exploitation =
    never use configs outside the stage-1 eps-Pareto products"). ts3 (and ccr) scored only FA x FM x FK -- the strict
    stage-1 fronts (6.1M / 6.7M of 1.7e10 / 3.5e10 eps-product triples), contradicting why stage 1 keeps eps-bands.
    (a) Of the measured stage-2 (objective, wbits, eff_kv) front over all ~100k products of all arms, only 23% (Llama) /
        32% (Qwen) have all three parts on their stage-1 fronts; 77% / 68% use >= 1 off-front eps member (selection-biased:
        76% of all measured products are off-front, but the winners clearly live there too).
    (b) Pool simulation with the universe = every measured eps-product config (UNIVERSE=all), same ts3 (alternating
        budgets, Thompson), regret vs the full pool's best, +3000 evals: eps product 3.17 (Llama) / 2.16 (Qwen) vs fronts
        only 4.34 / 2.56 -- worse at every length (e.g. Llama 16K 4.17 vs 2.55).
    FIX: tests/elite_search.py --ts3_pool eps (default): each round's candidates = the fronts' product + ONE-PART SWAPS of every
    measured non-dominated product into every eps member of that part + a random eps-product sample as large as the fronts'
    product (dry run: 1.47e7 candidates, 613 front configs swapped, 19 s per round of model work). Everything stays inside
    the eps product; the Thompson draw explores within it. Real arm ts3eps_ent (entropy-mix docs, 50 x 200, launch_ts3.sh
    ts3eps_ent) -> held-out docs 16-23 per budget vs ts3_ent (box, fronts) and ts3alt_ent (alternating, fronts).

256. "COVERAGE CANDIDATES PREDICTED BETTER THAN THE FRONT" WITHOUT BUDGETS, AND IS THE SAMPLED UNCERTAINTY NEEDED? (stage2_pal.py C,
    5 seeds; 2026-10-14; user: "the main idea is finding coverage candidates predicted better than the current archive's
    Pareto front", "what is sampled uncertainty and should we consider it?"). Mean regret at +3000 (16/32/64/128K):
      ts3, alternating box / line, Thompson draw (adopted)   Llama 1.16 (1.01 1.20 1.16 1.27)   Qwen 1.03 (1.00 1.17 1.05 0.91)
      same, predicted MEAN instead of the draw (tsxm)        Llama 1.54 (1.28 1.46 1.79 1.61)   Qwen 1.21 (1.17 1.25 1.23 1.19)
      no budgets: P(beat front at own costs by 1%) + fantasy Llama 1.66 (1.40 1.74 1.77 1.75)   Qwen 1.39 (1.35 1.50 1.43 1.30)
      no budgets: E[gain over front - 1%] + fantasy          Llama 1.63 (1.45 1.72 1.69 1.66)   Qwen 1.44 (1.39 1.50 1.49 1.36)
    (a) The SAMPLED uncertainty is the ingredient that matters: removing it costs +0.38 (Llama) / +0.18 (Qwen) at every
        length. The model cannot separate near-ties (error 2.7% > 1% tie), so a deterministic rule keeps measuring the
        configs it is surest about, while the draw spreads measurements over the near-best set where the real winners hide.
    (b) The budget-free PI / EI with a Kriging-believer fantasy (the user's idea in its direct form) lose to ts3 by 0.4-0.5:
        with a flat sigma (248 A) both rank like the predicted margin -- deterministic again, the same failure as (a).
    Caveat (251): the pool's truth is the 8-document value; the draw's gains are search-document gains and may partly be
    document luck -- the real arm ts3alt_ent is judged on held-out documents 16-23.

255. PICK FROM THE EMPTY SPACE OF THE MEASURED FRONT, NOT RANDOM BUDGETS (stage2_pal.py C, 5 seeds -- deterministic; 2026-10-14;
    user: "we can pick candidates from the empty space of the current archive's Pareto front over iterations, not random").
    Each pick = the eligible candidate farthest (normalised (wbits, eff_kv)) from every measured front point, then it counts
    as a front point (maximin filling). Mean regret at +3000 (16/32/64/128K):
      gap   (eligible: predicted on the front, within the 1% tie)   Llama 1.50 (1.16 1.65 1.50 1.67)   Qwen 1.21 (1.18 1.29 1.32 1.06)
      gapi  (eligible: predicted to improve by > 1%)                Llama 1.82 (stops at 2,440 evals)  Qwen 1.32 (1.34 1.42 1.30 1.25)
      vs ts3 (random box) 1.47 / 1.14, alternating box / line 1.16 / 1.03, lines 1.00 / 1.00.
    Both FAIL the rule (Llama 32K +0.20, Qwen 16K / 32K +0.15). Reading: the gap decides WHERE well enough, but the pick inside
    it is the model's mean alone -- no exploration, so configs better than predicted are never found, and cost-space
    distance does not see how much loss a gap hides. Hybrid under test (gts, job 1148555): the gap sets WHERE (a box cap at
    the emptiest front point), Thompson + the 1% incumbent check choose WHAT inside it.
    HYBRID RESULT (gts): Llama 1.47+-.08 (1.27 1.49 1.46 1.65), Qwen 1.24+-.03 (1.11 1.31 1.30 1.22) -- no better than random
    boxes and worse at Llama 16K / Qwen 32K -> fails. DECISION (rule + tie-break fixed in 254): the only variant that passes is
    the ALTERNATING box / line budget -> tests/elite_search.py --ts3_budget alt (now the default; box = the old runs).
    Caveat: the pool's truth is the search-document value; whether the budget shape also lowers HELD-OUT regret is tested by a
    real arm, ts3alt_ent (entropy-mix documents, 50 x 200; jobs from launch_ts3.sh ts3alt_ent), judged against ts3_ent on
    the final held-out documents 16-23 per budget.

254. HOW ts3 DRAWS ITS BUDGETS: BOX CAPS vs DEPLOYMENT LINES, RANDOM vs SOBOL (stage2_pal.py C, 5 seeds; 2026-10-14; user:
    "why do we use random? isn't there a better way?"). A box cap (wbits <= u, eff_kv <= v) also selects configs that NO
    deployment chooses; a deployment budget is a LINE c1 wbits + (L/128K) c2 eff_kv <= M - c0. Variants of the same Thompson
    pick (1% tie), mean regret over 16/32/64/128K at +3000 evals (per length):
      Llama  box random (ts3)   1.47+-.05 (1.10 1.45 1.55 1.76) | box Sobol 1.44+-.08 (1.06 1.32 1.74 1.66)
             LINE random        1.00+-.06 (1.01 1.05 0.87 1.06) | line Sobol 1.04+-.09 (0.98 1.06 0.96 1.16)
      Qwen   box random (ts3)   1.14+-.05 (1.03 1.13 1.24 1.15) | box Sobol 1.14+-.07 (1.04 1.22 1.19 1.10)
             LINE random        1.00+-.03 (1.15 1.15 0.94 0.75) | line Sobol 1.01+-.06 (1.23 1.03 0.96 0.81)
    (line = slope uniform over angles in the normalised (wbits, eff_kv) plane, i.e. every L in (0, inf), level uniform.)
    Sobol changes nothing: randomness is not the problem. The budget SHAPE is: lines cut regret by 32% (Llama, better at
    32 / 64 / 128K) and 12% (Qwen, better at 64 / 128K) -- but Qwen 16K is +0.12 worse (n.s., 1.7 SE), past the fixed 0.1
    tolerance -> NOT adopted as is. Cause: KV is cheap for Qwen (0.055 GiB per eff-KV bit at 16K vs 0.76 per W bit), so a
    16K budget line is ~7 degrees from the wbits axis, and a uniform angle puts few draws there; box caps cover axis-aligned
    budgets naturally. Next: the angle uniform in RAW bits (both axes are bits; no data-dependent range scaling), job 1148332.
    RAW-BITS ANGLE (1148332): Llama 1.12+-.08 (1.26 1.29 0.91 1.01), Qwen 1.14+-.03 (1.45 1.30 1.08 0.73) -- the eff_kv range
    is wider in bits, so the angles tilt further toward long contexts: 16K worse for both (Qwen +0.42). Any fixed angle prior
    IS a length prior; box caps favour short contexts, lines long ones. Next: box and line budgets alternating draw by draw
    (tsx, job 1148374) -- no number to set, each family covers what the other misses.
    ALTERNATING BOX / LINE (tsx): Llama 1.16+-.11 (1.01 1.20 1.16 1.27), Qwen 1.03+-.04 (1.00 1.17 1.05 0.91). vs ts3 (box):
    Llama better at 32 / 64 / 128K, Qwen better at 64 / 128K, worse nowhere beyond 0.1 -> PASSES the fixed rule (lines alone
    stay better at Llama's long contexts but fail Qwen 16K). Tie-break fixed BEFORE the front-gap result (255): among the
    variants that pass, the lowest mean regret over the 8 (model, length) cells; within one seed sd -> the simpler rule.

253. P2 -- MORE HELD-OUT DOCUMENTS FOR THE SHORTLIST BUY ALMOST NOTHING (login node, armsho200_ts3x per-document values;
    2026-10-14). Contenders = every arm's top-3 in a budget box (11-12 per budget, 40 budgets x 16/32/64/128K per model).
    Choose with k held-out documents, score the pick on 4 OTHER documents (disjoint), 50 splits:
      Llama  k=1 5.75%, k=2 5.51, k=3 5.07, k=4 5.07  -> fit 4.34 + 1.45/sqrt(k): k=8 4.85, k=16 4.70, k=32 4.59
      Qwen   k=1 2.82%, k=2 2.79, k=3 2.59, k=4 2.51  -> fit 2.25 + 0.61/sqrt(k): k=8 2.47, k=16 2.40, k=32 2.36
    (the floor is inflated by the 4-document scoring noise; the slope is what more selection documents can buy). Going
    from 8 to 16 documents lowers objective regret by ~0.15 / 0.07 points -- far below the 1% tie level. NO-GO for
    "16 held-out documents per shortlist": the contenders a budget's shortlist holds are genuine ties on the document
    objective; what separates them for the benchmark is the RULER-calibrated choice (selection), not more documents.

252. P2 -- SEARCH DOCUMENTS: ENTROPY MIX vs STAGE-1 DOCUMENTS, BOTH UNDER ts3 (chain_ts3.sh -> arms_ts3ent.log; 2026-10-14).
    ts3 on the entropy mix (16 docs @4K, finding 234) vs ts3 on stage 1's docs 0-7 @8K, 50 x 200 each; each arm's top-3 per
    budget (10 budgets x 16/32/64/128K) re-measured on the FINAL held-out docs 16-23 @8K (disjoint from both), per-budget
    paired 95% CI. Significant cells: Llama 32K 5.28 GiB -6.7% [-12.4, -0.7] (ent better), Qwen 128K 5.93 GiB -3.3% [-6.4,
    -0.1] (ent better); worse nowhere (0 of ~76). Rule (fixed before: better somewhere, worse nowhere) -> PASSES, narrowly:
    2 wins in ~76 cells is also what chance gives. Decision: the entropy-mix documents become the stage-2 search documents
    (label-free, same procedure for any model, documents disjoint from stage 1 and both held-out sets); the gain is small.

251. P1 -- ts3 vs RANDOM-TARGET BO (rand) vs EvoPress (evo) ON HELD-OUT DOCUMENTS, PER BUDGET (chain_ts3.sh -> arms_ts3.log;
    arms_ci.py; 2026-10-14). 50 x 200 each (evo: 80k doc-evaluations = 5.1k full + partial), each arm's top-3 per budget at
    16/32/64/128K (10 budgets each over the seed's 5-95% memory range) re-measured on docs 8-15, paired 95% CI per budget:
      ts3 vs rand   Llama: worse 1 (16K 5.19 GiB +5.6% [+0.2, +11.4]), better 1 (64K 6.59 -11.8% [-19.0, -4.0])
                    Qwen:  worse 0, better 2 (32K 4.94 -3.8% [-5.9, -1.6]; 64K 5.27 -4.4% [-7.6, -1.1]); all others n.s.
      ts3 vs evo    Llama: no significant cell;  Qwen: ts3 better at 9 budgets (16K x2, 32K x4, 64K x2, 128K x1), worse 0
      evo vs rand   evo worse at 3 (Llama) + 9 (Qwen) budgets, better at 3 (Llama) + 0
    -> ts3 ~ rand (3 wins / 1 marginal loss in ~76 cells), ts3 > EvoPress. The fixed rule (worse nowhere) fails by ONE
    cell whose CI barely excludes 0. Tie-break fixed now, on fresh data: the 4 significant ts3-vs-rand cells re-measured on
    the final held-out docs 16-23 (jobs 1144111 / 1144112, dirs <m>_armsho200_ts3x_confirm); ts3 replaces rand if the
    Llama 16K 5.19 loss does not replicate (CI includes 0 or favours ts3). Either way ts3 needs no GP and no targets.
    TIE-BREAK RESULT (docs 16-23): Llama 16K 5.19 +1.6% [-7.6, +11.8], Llama 64K 6.59 -3.3% [-12.2, +6.5], Qwen 32K 4.94 -1.9%
    [-6.3, +2.8], Qwen 64K 5.27 -0.4% [-5.9, +5.3] -- neither the loss nor the wins replicate: ts3 and rand are EQUIVALENT on
    held-out data. DECISION: stage 2 = ts3 (no GP, no deployment targets, ~7 s of model work per round) on the entropy-mix
    documents (252). Selection + RULER of the ts3_ent archive vs the split grid launched: 16 / 64 / 128K via chain_bo3sel.sh
    <m> ts3_ent (S1TOP=1), and 32K via chain_32k.sh (no 32K grid, labels or RULER existed: budgets = 10 over the seed's
    5-95% memory range, split-grid picks over the full fronts, calibrated pick from the CROSS-LENGTH correction on the 16 /
    64 / 128K labels (222 / 205 rows), RULER@32K seed 0 for selection AND grid picks, seed 1 where they differ).
    HELD-OUT CURVE (the question left by 250): ts3's top-3 per budget at rounds 50 / 100 / 150 vs round 200, same docs 8-15:
      Llama  r50 -0.68% (mean over 34 budgets; sig. worse 0, better 1), r100 -0.42% (0 / 0), r150 +0.03% (0 / 0)
      Qwen   r50 +0.45% (40 budgets; worse 1, better 0),               r100 +0.30% (0 / 0), r150 +0.12% (0 / 0)
    (positive = the earlier round is worse). The last 7,500 of 10,000 evaluations bought NOTHING measurable on held-out
    documents, while the search-document regret kept falling (250) -> after ~2,500 evaluations ts3 chases 8-document noise
    (248 D). Consequences: (P1) the evaluation budget beyond ~2.5k is wasted on configs; the stop signal of 250's mask
    (fires at ~2.5k on Llama) is where the held-out curve flattens; (P2) the remaining lever is documents, not configs.

250. PSI PIECES ADDED TO ts3 (stage2_pal.py C, 5 seeds; 2026-10-14; user: "can we combine something used in PSI search?").
    Taken from PSI (second_search_new.py) only what does not depend on W-build reuse: (f) the Kriging-believer FANTASY (a
    pick enters the incumbents at its predicted value for the rest of the round) and (m) the "can beat the front" MASK
    (eligible only if the predicted MEAN beats the measured record at its own (wbits, eff_kv) by the 1% tie; an empty set =
    stop). Pool now includes ts3's own measurements (21.6k / 22.2k on-front triples), so regrets are higher than in 249.
    Mean over 16/32/64/128K (+-sd over seeds):        +1000        +2000        +3000 (evals used)
      Llama  ts3 as run (1% tie)                      2.23+-.10    1.67+-.09    1.35+-.11 (3000)
             + fantasy                                2.25+-.11    1.69+-.07    1.37+-.10 (3000)
             + fantasy + mask                         2.30+-.12    1.72+-.10    1.68+-.09 (2470: the mask emptied)
      Qwen   ts3 as run                               1.85+-.11    1.35+-.04    1.11+-.05
             + fantasy                                1.85+-.06    1.38+-.05    1.09+-.04
             + fantasy + mask                         1.85+-.06    1.48+-.04    1.31+-.02
    Rule (fixed before): replace ts3 only if no worse at every length (0.1 pt) and better somewhere or equal with fewer
    evaluations. Fantasy: a tie -> not adopted (no harm, no gain). Mask: worse (Qwen at every length, Llama stops at ~2.5k
    evaluations with ts3's 2k regret) -> rejected ON THE SEARCH DOCUMENTS. Caveat: the pool's truth is the 8-document value,
    and 248 D says improvements the model does not predict are largely document noise -- so whether the mask's early stop
    loses anything on HELD-OUT documents is open. Test (cheap, no new search): held-out re-measure (docs 8-15, per document)
    of ts3's top-3 per budget at rounds 50 / 100 / 150 (jobs 1143116-27; round 200 comes with chain_ts3.sh) -> the
    held-out curve vs evaluations. If held-out regret stops falling while search-document regret keeps falling, ts3 is
    chasing noise and the mask's stop is the efficient rule (P1 cost); if it keeps falling, the full budget is earned.

249. POOL SIMULATION OF STAGE-2 ACQUISITIONS -> STAGE 2 = THOMPSON SAMPLING PER RANDOM (WBITS, EFF_KV) BUDGET (ts3)
    (stage2_pal.py C; 2026-10-13). Universe = the 14.3k measured triples ON the front product (truth = their measured value),
    start = the seed archive, batch 50, 60 rounds; regret = deployment pick vs the pool best, mean over 49 memory levels at
    16 / 32 / 64 / 128K. Rule fixed before: adopt if <= random and greedy at every length (0.1 pt tolerance), lower at >= 1.
      +3000 evals (1 seed)       Llama 16/32/64/128K          Qwen 16/32/64/128K
        greedy 4-D / 3-D         0.96 1.36 1.58 1.38 / 0.69 1.08 1.21 1.00    1.01 0.90 0.88 0.88 / 0.89 0.90 0.94 0.87
        eps-PI 4-D / 3-D         0.86 1.30 1.57 1.33 / 0.64 1.02 1.35 1.08    1.11 0.99 0.91 0.76 / 0.87 0.91 0.82 0.75
        eps-PAL 4-D / 3-D        1.86 1.71 1.65 0.96 / 1.92 1.65 1.55 1.01    1.39 1.51 1.19 1.11 / 1.27 1.46 1.19 1.10
        Thompson 4-D orthants    0.67 1.26 1.77 1.92                          0.85 0.71 0.71 0.59
      +3000 evals (5 seeds)      mean over lengths (per length)
        random (pool)            Llama 0.82+-.08 (0.72 0.79 1.04 0.75)     Qwen 0.74+-.05 (0.65 0.78 0.75 0.77)
        band3 (uniform in band)  Llama 0.82+-.06 (0.70 0.84 0.99 0.74)     Qwen 0.71+-.02 (0.60 0.78 0.69 0.77)
        ts3                      Llama 0.83+-.12 (0.39 0.81 1.12 1.01)     Qwen 0.63+-.03 (0.69 0.62 0.68 0.51)
        greedy3                  Llama 1.01+-.03 (0.73 0.99 1.32 0.99)     Qwen 0.88+-.03 (0.84 0.92 0.94 0.83)
    (a) 3-D beats 4-D for every acquisition (e.g. Thompson Llama 128K 1.92 -> 0.97; greedy Llama 16K at 2,000 evals 1.45 ->
        0.94). (b) eps-PAL is the worst: its max-sigma rule follows a sigma that carries no information (248). (c) No model
        ordering beats uniform sampling of the POOL by much -- but the pool is curated (the exact arm's per-budget picks); in
        the real product the 3-D band holds 0.8-4M triples (248 E), so uniform band sampling does not transfer. (d) ts3 is
        best for Qwen at every length but 16K (tie) and ties Llama on the mean (better 16K, worse 128K). DECISION: ts3, the
        scale-robust rule (one Thompson pick per random budget, kept only if it beats that budget's measured incumbent by the
        1% tie level); by the fixed rule it is not dominant on Llama 128K, which the real held-out comparison decides.
    ts3 (tests/elite_search.py --acq ts3): candidates = every triple of the three stage-1 fronts; composition model
    (_CompModel: stage-1 values + rank-2 identity interactions + Laplace sigma) refitted every round; per pick a budget u
    uniform over the candidates' (wbits, eff_kv) box (an epsilon-constraint on both costs), a draw mu + sigma N(0,1) over the
    unmeasured triples that fit, the minimum measured on all documents. No length, memory, bins, constraint count or grid.
    Why a different method from stage 1: stage 1 searches a per-layer genome with no enumerable candidate set and no free
    predictor (population search); stage 2's candidates are a finite product whose objective a free model predicts as well
    as an 8-document measurement (248 D), so the only decision is WHICH predicted contenders to measure for each budget --
    Thompson sampling per random budget (Russo & Van Roy 2014; random-constraint form of Paria et al. 2019).
    Jobs (A100, 50 x 200, master + 3 helpers): ts3 Llama 1141983 / Qwen 1141988 (P1); ts3_ent Llama 1141992 / Qwen 1141996
    = the same on the entropy-mix documents (P2, replaces ccr_ent). ccr / ccr_ent CANCELLED (4-D linear constraints --
    which, contrary to 247, do NOT reach every Pareto point: only orthant epsilon-constraints do -- and a race that stopped
    7-15% of the picks while halving throughput). evo (EvoPress baseline) continues. Judged on held-out documents per
    budget at 16 / 32 / 64 / 128K vs rand (BO) and evo, then RULER selection vs the split grid.

248. WHY NO STAGE-2 METHOD SEPARATES: THE 4-OBJECTIVE FRONT IS THE WHOLE PRODUCT AND THE MODEL'S LEFTOVER ERROR IS
    DOCUMENT-NOISE SIZED (stage2_pal.py A / B / D / E; 2026-10-13; user: "why PSI? it is targeted for multi-KV companions",
    "why can't we find a method for the eps-front product without length and memory?").
    PSI dropped: its machinery (W rows, KV companions, skeleton columns, cost-aware greedy, 2-D grid) exists for an expensive
    W build shared by cheap KV swaps (the user's point in 129); with the AWQ table a build is 0.7-1.9 s vs ~6.5 s per
    evaluation, and its plain staircase utility already degenerated into filling bit resolution (145 c).
    (B) 4-D is degenerate: if the joint objective rises with each member's stage-1 loss (R2 0.99), no triple is cheaper on
        all three axes AND better than another front triple, so EVERY triple of the three fronts is Pareto-optimal in
        (objective, attention, MLP, eff_kv). eps-PAL (eps 1%, beta 1.96) leaves 94.3% of the 6.14M Llama triples undecided from
        the seed archive and 87.8% after all 88k measurements. (F, model fitted on all ~90k products, exact dominance) the
        predicted 4-D front holds 2.04M / 2.64M triples (33% / 39%; the fitted squares / interactions are not perfectly
        monotone), the 3-D (objective, wbits, eff_kv) front 35k / 98k (0.6% / 1.5%) -- 58x / 27x smaller.
        Memory check (get_net_info, 150 random triples, Llama): memory = 2.2016 + 0.8122 attention-bits + 0.8124 MLP-bits +
        (L / 128K) x 1.0012 eff_kv GiB at L = 1K / 16K / 128K / 1M, max |rel err| 4e-4 -- attention and MLP bits carry the
        same coefficient, so memory at ANY (L, M) sees them only through wbits: a triple off the 3-D front is beaten by one
        that is no larger in wbits and eff_kv, hence feasible wherever it is, at every (L, M). The 4th axis adds no
        deployment constraint, only a dimension the front spreads along. -> 247's 4-objective correction is WITHDRAWN: the length/
        memory-free target is (objective, wbits, eff_kvbits), second_search.py's objectives; the attention/MLP split (240) is
        kept by selection (eps-band shortlist + calibrated benchmark model), not by a fourth search axis.
    (E) even in 3-D the eps-PAL band is 47% / 59% of the product from the seed, 14% / 30% after 88k measurements (Llama /
        Qwen): millions of triples the model cannot rule out at the 1% tie level.
    (A) the composition model's uncertainty is calibrated on average (random held-out 20%: z sd 1.04 / 1.03, 94% inside
        +-1.96 sigma) but FLAT (sigma p10-p90 0.0273-0.0285) and blind to where errors are (Spearman(sigma, |err|) -0.03 /
        +0.03); on unseen KV members the error doubles (0.052 / 0.029) while sigma does not (z sd 1.86 / 1.34).
    Residual sd 0.029 / 0.022 = the 8-document noise itself (per-document config x document sd 0.09 / 0.053, / sqrt 8 =
        0.032 / 0.019).
    (D) held-out re-measures (2,017 / 1,992 rows; 118 / 110 selection groups of >= 3 contenders), model fitted WITHOUT those
        configs. Error sd vs held-out: 8-doc measurement 0.056 / 0.040, model 0.055 / 0.044, their average 0.054 / 0.040.
        Held-out regret of the group's pick: measured 3.25 / 1.41%, model 3.33 / 1.82%, average 3.22 / 1.64%; Kendall tau
        .372 / .455, .391 / .478, .401 / .493. The free model predicts held-out loss about as well as an 8-document
        measurement, so measuring more configs on the same documents adds little -- why every acquisition rule ties.
    Racing: ccr stopped only 7-15% of its picks within 8 documents (Llama rounds 30-34: 23-26 of 27 survive; ccr_ent 56-69 of
        80 on 16 documents) and chunk-1 evaluation halved throughput.

247. STAGE 2 IS LENGTH- AND MEMORY-FREE: THE (OBJECTIVE, WBITS, EFF_KVBITS) FRONT (2026-10-13; user: "should the 2nd search
    consider length or memory?", "one of the previous approaches considered loss / wbits / kvbits and selected by length and
    memory in the benchmark phase -- why not similarly?"). Memory at any context length is c0 + c1 wbits + L c2 eff_kvbits
    (exactly linear; the bo3 code fits it per context), increasing in both costs, so the best config of EVERY (L, M) lies
    on the front over the costs; L and M belong to selection only. CORRECTED the same day (user: "then the objectives should
    be attention, MLP, eff_kv, loss"): wbits alone would drop the attention / MLP split the benchmark cares about (240), so the
    front is 4-objective (objective, attention bits, MLP bits, eff_kvbits), binned in rotated coordinates (wbits = memory,
    attention-minus-MLP bits = the split, eff_kvbits): 6 x 4 x 4 cells (88 non-empty). REPLACED again (user: "I prefer no
    bins; if bins are needed they must be automatic"): NO BINS -- each round draws 96 random epsilon-constraints on the three
    costs (w ~ Dirichlet(1,1,1) over costs scaled to their 1-99% range, level B uniform), and races the 16 best predicted
    triples under each (evo: one elite per constraint, drawn once). Minimising the objective under random constraints
    reaches every point of the front (epsilon-constraint method; random scalarisations, Paria et al. UAI 2019); memory at
    any L is one such constraint. Instead of 8 lengths x 12 memory levels; the
    six runs resumed from their archives (ccr / ccr_ent / evo: Llama 1141021 / 1141025 / 1141029, Qwen 1141033 / 1141037 /
    1141041). Stage-2 methods are compared on the held-out (objective, wbits, eff_kvbits) attainment surface (length-free),
    the benchmark per (L, M) at RULER 16 / 32 / 64 / 128K. Keep an eps-band, not only the front: the objective underprices
    attention-heavy configs (240), which the calibrated selection needs. Finding 246's benchmark model belongs to SELECTION.

246. A BENCHMARK MODEL IS THE BETTER STAGE-2 TARGET, AND IT TRANSFERS ACROSS CONTEXT LENGTHS (bench_model.py ->
    bench_model.log; 2026-10-13; user: "why don't you find or suggest better 2nd search methods?"). Every stage-2 method so
    far optimised the document objective, whose in-box agreement with RULER is moderate and whose search gains vanish on
    held-out documents; the RULER gains came from the benchmark-aware choice. Offline, existing RULER labels only (Llama
    16K 102 / 64K 37 / 128K 37 configs, Qwen 84 / 37 / 40), features = log memory, attention / MLP bits, K / V bits, K / V
    keep, log held-out objective:
      R  leave-one-budget-out regret (RULER points) within a length:
                       proxy only   calibrated GP   pairwise ranker (RankNAS-style)
           Llama 16K   1.26         0.95            1.62
                 64K   0.93         0.75            0.97
                 128K  0.85         0.30            0.60
           Qwen  16K   2.23         0.63            0.64
                 64K   1.05         0.33            0.63
                 128K  0.82         0.44            0.72
         -> the calibrated GP is best in 6/6 cells; the pairwise ranker is not better than it (rejected).
      T  leave-one-LENGTH-out (model trained on the other two lengths, scored at the held-out one), in-box Spearman / regret:
           Llama 16K   proxy +.33 / 1.26   calibrated (other lengths) +.59 / 0.79
                 64K         +.61 / 1.04                              +.66 / 0.67
                 128K        +.60 / 0.68                              +.91 / 0.46
           Qwen  16K         +.21 / 2.23                              +.53 / 0.56
                 64K         +.88 / 1.05                              +.97 / 0.25
                 128K        +.52 / 0.74                              +.88 / 0.47
         -> a benchmark model from OTHER lengths ranks same-memory configs at an unseen length better than the objective in
            6/6 cells: benchmark knowledge transfers across L, so a benchmark-targeted stage 2 can serve arbitrary L.
    Proposal (to test, not adopted): stage 2 = compose the candidates of every (L, M) (free) -> rank them by the benchmark
    model on (allocation features, composed objective) -> race the top ones on documents to fix the objective feature ->
    pick by the benchmark model; RULER budget spent where the model is least sure (multi-information-source optimisation,
    Poloczek et al. NeurIPS 2017). Real test: picks at 16 / 32 (no labels there) / 64 / 128K, RULER vs the objective-ranked
    picks of the same archive and vs the split grid. Caveats: 37-40 labelled configs at long lengths; no CI yet.

245. DECISION: STAGE 2 = COMPOSE-CORRECT-RACE (2026-10-13; user: "why don't you still decide the 2nd search?", "if 1st
    and 2nd use different search methods there should be plausible reasons"). Decided now, not after another comparison:
      method  compose the candidates of every (L, M) from the product of the three stage-1 fronts (exact Pareto sum under
              the additive model), correct with the rank-2 interaction model (244), race the top-16 per deployment cell over
              documents (16 -> 8 -> 4 -> all documents); documents = the entropy mix (234), disjoint from stage 1 / held-out.
      why not BO   needs target lengths by construction and fails away from them (242); its search-document gains do not
              survive held-out documents at 16K (241) -- it spends evaluations on noise.
      why not the stage-1 algorithm (NSGA-II + surrogate)   tested on the product (241): worse in 1-4 cells.
      why a different method from stage 1 (structural reasons):
              stage 1  one group, a per-layer genome of 100-200 linears x 3 bits, strong interactions inside the group at low
                       bits (MCKP fails below ~2.7 bits, finding 'MCKP vs NSGA'), no decomposition to exploit -> a population
                       search with a surrogate is the right tool;
              stage 2  three parts, near-additive (stage-1 values explain R2 0.99; rank-2 identity interactions take in-box
                       tau to 0.83-0.88), memory exactly additive and affine in L -> the answer for ANY (L, M) is a lookup in the
                       composed front; what is left is (a) interactions near the front and (b) document noise as large as the
                       gaps -> a model refit and racing, not exploration.
    Falsification (not a new comparison): on held-out documents at all 7 lengths, compose-correct-race must be worse than
    the random-target BO at no budget; EvoPress-style evolution (the closest published method, kept as the baseline the
    paper needs) replaces it only if better somewhere and worse nowhere. Either way the decision is taken by that rule.

244. TWO NEW IDEAS TESTED OFFLINE FOR STAGE 2 (stage2_new.py -> stage2_new.log; all 82-87K measured products of all arms):
    (N2) LOW-RANK INTERACTIONS OVER PART IDENTITIES -- ADOPTED. Joint log objective = additive model on the parts' stage-1
         values + rank-r factorizations of the residual for attention x KV, MLP x KV, attention x MLP (ALS):
                                 residual sd (log)          in-box Kendall tau @16K
                                 additive   +rank-2         additive   +rank-2
           Llama  random 20%     .0558      .0282           .685       .827
                  unseen KV      .0578      .0507           .674       .692
           Qwen   random 20%     .0330      .0218           .816       .880
                  unseen KV      .0321      .0266           .803       .833
         Interactions are low-rank and learnable for members already seen -- exactly the near-front members the race
         measures. Built into ccr's correct step; the four ccr runs resumed with it (jobs 1140316 / 1140321 / 1140325 / 1140329).
    (N3) CONTROL-VARIATE RACING -- REJECTED. Removing each document's offset and sensitivity slope (fitted on other configs)
         leaves the in-box tau of a 2-document estimate unchanged (Llama .643, Qwen .697): within a box all candidates share
         the documents, so offsets already cancel and a common slope does not change the order.

243. STAGE 2 REDESIGNED AROUND THE DECOMPOSITION: COMPOSE-CORRECT-RACE, NO BO (tests/elite_search.py --acq ccr;
    2026-10-13; user: "why keep BO, which is not for arbitrary length and memory?", "why don't you suggest better methods
    than BO?", "do you still understand the goal and intention?"). The intention of stage 2 is to EXPLOIT the stage-1
    decomposition for every deployment (L, M), not to run a generic optimizer; three measured facts say how:
      (i)  the joint objective is predicted by the parts' stage-1 values (123: R2 0.99; residual sd 4.6% in log on the
           3,718 decomposable seed products) and memory is additive and affine in L -> the candidates of ANY (L, M) are
           composed from the product of the three stage-1 fronts (172 x 120 x 325 / 195 x 129 x 244 = 6-7e6 triples) for free;
      (ii) the residual (interactions) only matters near the composed front -> the model is refitted on every fully
           measured product;
      (iii) document noise (~2%) is as large as the gaps between contenders (search-document gains vanished on held-out at
           16K, 241) -> evaluations go to separating contenders over documents, not to exploring: per (L, M) cell (8 lengths
           log-spaced 1K-1M x 12 memory levels) the composed top-16 race on the first quarter of the documents -> 8 on the
           second -> 4 on all documents (successive halving; Hyperband, EvoPress multi-step selection).
    Budget = 50 x 200 x documents doc-evaluations (= the BO arms). Evaluator/pool: an arch may carry '_docs' (utils.eval
    DOC_SUBSET). Offline dry run (fake evaluator): 96 cells, 1,536 raced -> 359 fully measured per sweep, 7,178
    doc-evaluations -> ~11 sweeps. Runs: ccr (seed on stage-1 documents 0-7) Llama 1139776 / Qwen 1139784; ccr_ent (the
    same on the entropy-mix documents, P2 inside the search) 1139780 / 1139788. Judged against rand (the best of the BO
    family) on held-out documents at 7 lengths, then RULER; rule: worse nowhere, better somewhere; ties -> the cheaper.
    Cancelled as no longer needed: the random-target BO's RULER runs, its entropy-document run, the BO-variant comparison.

242. OVER THE WHOLE LENGTH RANGE, THE LENGTH-FREE RANDOM-TARGET SEARCH IS THE ONE NEVER CLEARLY WORSE (bo3_candidates.py
    --arms_ho read --arms_lengths 4096 32768 262144 1048576 -> arms_untargeted.log; 2026-10-13). Same held-out protocol
    as 241 at lengths no arm targets (10 budgets each). Per budget, BO or BO-span vs rand (random (L, M) targets over
    1K-1M): budgets where it is better / worse, Wilcoxon p:
                    4K              32K            256K           1M             (16K / 64K / 128K from 241)
      Llama BO      0/10 (.002)     4/5            4/4            2/4            8/11, 5/4, 6/2 (.05)
      Qwen  BO      4/4             7/3 (.06)      5/5            2/8 (.02)      9/7, 6/2, 5/3
      Llama BO-span 5/3             5/4            3/4            1/2            8/11, 4/4, 6/2
      Qwen  BO-span 5/3             5/5            4/4            7/2            6/9, 5/4, 3/6
    Mean held-out value vs the seed archive, rand: Llama 4K -3.3%, 32K -1.1, 256K -3.5, 1M -15.8; Qwen -2.3, -0.6, -1.5, -6.3.
    BO with fixed targets fails outside them (Llama 4K +2.5% vs seed, worse than rand at 10/10 budgets; Qwen 1M +1.6%,
    worse at 8/10); BO-span ties rand by rank but fails the lowest budgets (241). Decision for the goal (any L, M, one
    search): the stage-2 method is the random-target search; BO with fixed targets is retired. Variants built on it
    (monotone-bound pruning, attention <-> MLP budget-preserving moves) are running against it.

241. HELD-OUT COMPARISON OF THE SEVEN STAGE-2 SEARCHES AT 50 x 200 (bo3_candidates.py --arms_ho, held-out documents 8-15;
    per budget in arms_ho_budgets.json, scratchpad arms_pb.py; 2026-10-13). Per budget box: best held-out objective among
    each method's top-3, relative to the seed archive. Against BO (targets 16 / 64 / 128K), per length: budgets where the
    method is better / worse, Wilcoxon over budgets (p):
                       Llama 16K       64K           128K          Qwen 16K       64K           128K
      rand (random L, M)  11/8 (.52)    4/5 (.86)    2/6 (.050)    7/9 (.30)     2/6 (.11)     3/5 (.25)
      BO-span (1K-1M)     10/8 (.98)    3/5 (.40)    4/4 (1.0)     5/9 (.25)     3/5 (.46)     2/5 (.063)
      exact (DONNA-style)  4/12 (.008)  2/5          4/2           3/12 (.007)   1/7 (.039)    1/7 (.055)
      comp (lattice)       4/15 (.003)  5/5          4/5           2/15 (.001)   1/7 (.016)    3/5
      LS                   6/12 (.053)  3/7          2/8 (.16)     6/11 (.031)   0/8 (.008)    1/7 (.016)
      NSGA                 7/8          4/5          6/4           5/8           1/6 (.031)    3/5
    (a) No method is better than BO at any of its target lengths. BO-span ties by rank but fails the lowest budget of
        every length by +24..+48% (spreading 6 targets thins the low-memory corner); rand ties except Llama 128K (2/6).
    (b) CORRECTION (2026-10-13, user: "why use BO, which is not for arbitrary length and memory?"): these three lengths
        are BO's own targets, so this comparison favours it; the goal is ANY (L, M). Random (L, M) targets tie BO here
        (only Llama 128K borderline) and need no lengths -> the length-free arms are the reference from now on (new arms
        rbound / rswap are built on rand); the decision waits for the untargeted lengths. The search-document advantage of
        BO-span / rand at 1K / 4K / 256K / 1M (232) is NOT tested by this: those lengths are untargeted by BO. Held-out
        at 4K / 32K / 256K / 1M (10 budgets each, <m>_armsho200x) running, jobs 1133732-39.

240. WHY THE SPLIT FRONTS WIN: AVAILABILITY (SPLIT) x CHOICE (CALIBRATED) OF CHEAP ATTENTION BITS (irt_docs.py splitwhy
    -> split_why.json; gf2_s0_eval.py '_bud_arch'; 2026-10-13). Final-rule picks at every 16K budget from the one-W-front
    product vs the split product (212), held-out seed-0 generations:
    (a) WHAT IS GAINED: hard-retrieval tasks (multi-key 2/3, multi-value, multi-query, variable tracking) Qwen 4.03 GiB
        60 -> 75%, 4.21 71 -> 88; Llama 4.53 75 -> 86, 4.71 84 -> 95. Points lost to wrong / corrupted values (near-miss
        copies + wrong needles) Qwen 4.03 30 -> 20, Llama 4.71 19 -> 14. The extra bits go mostly to k / v (Qwen 4.03:
        k 2.96 -> 3.75, v 2.86 -> 3.79; MLP 2.10 -> 2.02; KV cache 2.74 -> 2.25, i.e. LESS KV and still +11.7).
    (b) WHY IT IS CHEAP: attention = 19% (Llama) / 13% (Qwen) of the weights -> 0.16 / 0.10 GiB per attention bit vs
        0.66 GiB per MLP bit; the split picks reach ~4 attention bits for 0.1-0.3 MLP bits.
    (c) WHO TAKES IT: attention - MLP bits of the picks: one W front +0.0..+0.7; split, objective-only choice -0.1..+0.7
        (except Qwen 4.39 +1.5); split, calibrated choice +0.3..+1.7, and >= +0.75 at all 8 budgets where split wins. The split makes the attention-heavy
        configs AVAILABLE (a single W search never samples attention >= MLP + 1, 187), the RULER-calibrated choice TAKES
        them (the objective underprices them by 9-17%, 188). Neither alone: the combined product's calibrated choice
        stays <= +0.6 (nothing to take), the split product's objective-only choice stays near the one-front allocation.

239. THE ONE SELECTION SEED CAN RUN 6 OF THE 13 RULER TASKS (irt_docs.py taskw -> irt_taskw.log; 2026-10-13, zero GPU).
    Configs with both RULER seeds; per memory box choose by a seed-1 label, score on seed-0 FULL RULER (13 tasks).
    Task reliability = in-box Spearman of a task's seed-0 vs seed-1 accuracy, taken from the OTHER boxes (leave-one-box-out).
    Regret (RULER points), label minus all-13, paired bootstrap over boxes (x = worse at 95%):
                         cost    L16K    L64K    L128K   Q16K    Q64K    Q128K
      all 13 tasks       1       0.52    0.27    0.44    0.43    0.47    0.52
      top-6 reliable     6/13    -0.20   +0.08   0.00    +0.05   +0.29   +0.26
      top-9 reliable     9/13    -0.13   +0.26   0.00    +0.07   +0.53   -0.06
      top-3 reliable     3/13    +0.02   +0.10   +1.22   +0.80x  +0.94   +0.57x
      13 tasks x 25      1/2     +0.17   +0.22   +0.08   +0.32   +0.61   +0.46x
      reliability-weighted 1     -0.11   +0.21   +0.66   +0.04   +0.53   -0.12
    (a) Reliable tasks are the same kinds everywhere: cwe (+.63..+.88), variable tracking, multivalue, multikey_3;
        single_1 / single_2 / squad are ~0 or negative (near ceiling or near floor: no config differences to measure).
    (b) Spreading the budget thin (13 x 25) is worse than spending it on the reliable tasks (top-6, same cost): the
        noise is in the per-task sample count, so fewer, discriminating tasks with all 50 samples keep the ranking.
    (c) Rule (cheaper label adopted if worse in no cell): top-6 and top-9 pass, top-3 and half fail; reliability
        weighting (same cost) is better in no cell -> rejected. Adopt top-6 for the one-seed CHOICE runs (the final
        report still uses all 13 tasks): 54% fewer selection GPU-hours. Caveat: 4-8 boxes at 64K / 128K, so these
        non-inferiority intervals are wide (Q64K upper +1.3); the tasks are chosen per model and length by the same
        leave-one-box-out reliability, so the procedure is automatic.

238. A WIDER DOCUMENT POOL DOES NOT HELP: LOW ENTROPY IS A WITHIN-CORPUS SIGNAL (irt_docs.py pool -> irt_pool.log;
    2026-10-13). Pool = gov_report 128 + 32 each of narrativeqa / qmsum / repobench-p (code), >= 8K tokens cut to 4K,
    same committees (bank_sl4096_<tag>, rescore_archive --dataset), FP16 entropy (doc_dependency --dataset). In-box
    Spearman with RULER minus that of the current choice (gov entropy mix 16), paired bootstrap over configs:
                         L16K      L64K     L128K    Q16K      Q64K     Q128K    better / worse
      pool entropy mix   +.099x    -.096    +.047    -.037     +.048    +.095    0 / 1
      pool lowest 16     +.108x    -.062    +.177    -.114*    +.032    +.158    1 / 1
      4 per corpus       +.039     -.023    +.157    -.042     -.015    -.004    0 / 0
      code entropy mix   +.112x    -.033    +.136    -.070*    +.011    +.143    1 / 1
      (nqa / qmsum mixes 0 better, 1 worse each)
    (a) The pool's lowest-entropy documents are code (entropy 0.83 / 0.58 vs gov 1.50 / 1.37; 14-15 of the lowest 16).
        Code is predictable by syntax, not by copying from far context, so cross-corpus low entropy does not carry the
        gov signal of 235 -- and code helps Qwen 16K while hurting Llama 16K: a model-specific effect, not a rule.
    (b) Rule (>= 2 better, none worse) fails for every set; 4-per-corpus ties everywhere -> ties go to the current,
        single-corpus choice. Search documents stay the gov entropy mix 16 @4K (234).

237. STAGE-1 DOCUMENT NOISE, AND LONGER DOCUMENTS FOR LONG BUDGETS (scratchpad s1noise_16k.py -> s1noise.json).
    (a) 400 eps-set members per stage-1 group re-measured on documents 24-31 (stage 1 used 0-7): in-bin Kendall tau
        0.68-0.79, member-level noise 2.6-2.7% (Llama) / 1.7-2.3% (Qwen) against eps = 10%, and only 66-83% of the
        10%-band membership survives the document change. Rule (noise >= 2.5% -> disjoint documents per stage and a
        wider eps): met for Llama -> stage 2 must not reuse stage-1 documents, and the eps-band should be widened to
        ~15% (10% + 2 x noise) when stage 1 and stage 2 use different documents.
    (b) 8 documents of 16K tokens on the long-context labelled configs: in-box agreement with RULER@64K / 128K
        Llama .60 / .52, Qwen .63 / .62 vs the entropy mix 16 @4K .62 / .66 / .64 / .64 (all CIs include 0, Llama 128K
        point clearly lower) -> no gain; ONE objective (entropy mix @4K) for every length.

236. A LOGIT-BASED RULER LABEL IS MORE REPRODUCIBLE BUT LESS VALID (irt_docs.py soft; per generation acc x exp(mean
    chosen log-prob of the first 8 tokens)). Configs with both seeds, in-box Spearman:
                        reliability (s0 vs s1)   validity (s1 label vs s0 acc)   one-seed regret (acc / soft)
      Llama 16 / 64 / 128K  acc .82/.59/.42  soft .89/.57/.60   acc .82/.59/.42  soft .69/.48/.32   .52/.27/.44 vs .62/.68/.52
      Qwen  16 / 64 / 128K  acc .75/.26/.88  soft .86/.60/.86   acc .75/.26/.88  soft .65/.39/.87   .43/.85/.52 vs .85/.47/.14
    Soft labels measure config differences more reproducibly, but those are confidence differences that mostly do not
    become accuracy differences (as finding 160): choosing by soft is worse in 4 of 6 cells. Rule fails -> the one-seed
    rule keeps accuracy.

235. WHY THE ENTROPY MIX WORKS, AND A CHEAPER-SCORING ALTERNATIVE (scratchpad entvariants.py, 4K bank, vs random-16;
    * better, x worse at 95%):
                       L16K     L64K     L128K    Q16K     Q64K     Q128K
      16 lowest-entropy   -.070*   -.024    +.056    -.093*   -.025    +.019
      16 highest-entropy  -.008    +.015    -.054    -.017    +.011    +.084
      8 low + 8 high      -.068*   -.080    +.106    -.041*   -.037    +.004
      quartile-stratified +.068x   +.018    +.009    +.003    -.006    +.008
      entmix 12 low + 4   -.107*   -.015    +.027    -.063*   -.051    +.005
    Mechanism: the signal sits in LOW-entropy documents -- where the FP16 model is confident, quantization damage shows
    as clear margin erosion (the same kind of near-deterministic continuation as copying a needle); high-entropy
    documents add nothing and spreading evenly over entropy is significantly WORSE than random for Llama. The entmix
    choice (finding 234) is therefore a mechanism, not a lucky variant; at 64K / 128K no variant differs from random.
    Sequential scoring (active-testing style: documents one at a time, stop when the running mean is 2 SE worse than
    the box's best): Llama 61-75% of the cost with the box best kept 28 / 28, but Qwen 32-42% of the cost with only
    16 / 28 kept -- unsafe. The fixed two-step screen (~67% of the cost, 55 / 56 kept) stays.

234. THE SEARCH DOCUMENTS AT THE 227 PROTOCOL (4K): ENTROPY MIX, NOT DEPENDENCE (DEP_SL=4096 irt_docs.py dep; dependency
    re-scored on the documents cut to 4K, 4K bank of all 128 documents). vs random of the same size [95% bootstrap]:
                       L16K      L64K     L128K     Q16K      Q64K     Q128K
      dep-2048  K=16   -.067*    +.032    -.113     -.009     -.012    -.013      1 win -> fails
      dep-512   K=16   -.026     -.119    +.101     -.048*    -.032    +.049      1 win -> fails
      entmix    K=16   -.109*    -.034    +.015     -.056*    -.039    -.007      2 wins, no loss -> PASSES
      entmix    K=8    -.090*    -.041    +.091     -.066*    -.005    +.006      2 wins vs random-8, but vs entmix-16:
                       Llama 128K -.495 vs -.659 (+.166 [-.01,+.39]) -> the cheaper set is not safe at 128K
    Cut to 4K a document keeps little long-range dependence (mean LSD@2048 0.099 vs 0.191 at 8K, key tokens 0.5%), so
    dependence stops ranking documents; the teacher-entropy mix of Na et al. (IJCAI 2021: mostly low-entropy plus some
    high-entropy examples) is what still helps. Absolute in-box rho, entmix-16 vs the current docs 0-15 @4K: L16K -.635
    vs -.498, Q16K -.319 vs -.261, L64K -.622 vs -.638, L128K -.659 vs -.684, Q64K -.643 vs -.613, Q128K -.637 vs -.668.
    DECISION (rule: >= 2 wins, no loss, same cost): search documents = the 16 bank documents whose FP16 window entropy
    at 4K is lowest (12) or highest (4) -- label-free, same procedure for any model, documents differ per model:
      Llama [1 5 6 10 13 34 39 65 67 93 95 98 102 103 120 121]   Qwen [5 39 41 54 58 65 70 82 96 101 103 105 114 115 122 123]
    cut to 4K; held-out re-measure docs 16-23 @8K (disjoint for both). Caveat: one of 12 label-free variants tried
    passed. Two-step scoring re-verified on this set (score the 8-document entropy subset -- 6 lowest + 2 highest --
    first, finish the other 8 only for the top quarter of each memory box): the box's 16-document best survives in
    55 / 56 boxes (Llama 128K 7 / 8), so the search costs ~5.3 s per config instead of 7.9 s.

233. LABEL-FREE DOCUMENT CHOICE FROM THE FP16 MODEL'S LONG-RANGE DEPENDENCE (tests/doc_dependency.py + irt_docs.py dep;
    user: "using random docs might be counter intuitive ... check related works"). Per bank document (128 @8K), the
    FP16 model's long-short difference on the window tokens (ProLong ACL 2024 / LongPPL ICLR 2025 style; c = 512 /
    2048 tokens of context), key-token share (LSD > 2), and entropy mix (Na et al. IJCAI 2021). Difference in in-box
    Spearman with RULER vs random sets of the same size [95% bootstrap over configs]; * = better, x = worse:
                       L16K            L64K            L128K           Q16K            Q64K            Q128K
      dep-512  K=16    -.073*          -.128 [n.s.]    +.073 [n.s.]    -.073*          -.055*          +.018 [n.s.]
      dep-2048 K=16    -.042*          -.122 [n.s.]    +.057 [n.s.]    -.052*          -.044*          -.003
      entmix   K=16    -.037*          -.038           +.044           -.107*          -.027           +.040
      lowdep (control) K=8: +.050x at L16K, but -.218* at L128K
    dep-512 / dep-2048 at 16 documents pass the rule (3 wins, no loss) and use no labels; entmix wins 2. Caution: at
    128K the dependency-chosen sets point the wrong way (n.s.) and the low-dependency control is significantly better
    for Llama -- long-range dependence at 8K is not what 128K RULER rewards. Before adoption the combination with the
    227 protocol (documents cut to 4K) is tested: dependency at 4K for all 128 documents (jobs 1131223 / 1131232) and
    the 4K bank for documents 32-127 (1131224-1131240), then the same 6-cell rule vs random 16 @4K.

232. STAGE-2 SEARCH FOR ARBITRARY LENGTH AND MEMORY: CANDIDATES FROM RELATED WORK, ALL RUN AS ARMS (user 2026-10-12: "keep
    suggesting and testing 2nd search methods ... NAS area or others ... for arbitrary length and memory"). Same seed,
    eps-sets, objective, A100 pool, batch 50, the FULL 50 x 200 = 10,000 evaluations each (user: "why do you again bring
    800 evaluation?" -- arms first launched at 40 rounds were extended with --resume, masters 1129378-1129408; the
    decision is taken at 10,000 only) (tests/elite_search.py --sampler bo3 --acq ...):
      BO        (ran) GP genome + attainment EI per (L in 16K / 64K / 128K) x 4 memory strata
      BO-span   same, L log-spaced 1K..1M (6 lengths) -- loss-memory made length-general        1128890 / 1128893
      comp      same GP, attainment-SURFACE EI in the length-free (attn-W, MLP-W, KV) cost space  1128659 / 1128662
      rand      same GP, EI at 50 RANDOM deployment targets (L log-uniform 1K..1M, memory uniform) per round -- random
                scalarizations converge to the whole front (Golovin & Zhang, ICML 2020); ParEGO-style   1128907 / 1128913
      LS        local search, no surrogate: one-part swaps of the best config fitting a random (L, M) target (White et
                al. 2020 "local search is state of the art for NAS benchmarks"; den Ottelander et al. 2021 multi-
                objective)                                                                             1128910 / 1128916
      NSGA      (ran) stage 1's NSGA-II + SubsetProblem on the product genes (Qwen stopped at 115 rounds: lost)
      exact     (ran) DONNA-style (Moons et al. ICCV 2021): predictor from part-level quality + exhaustive search over
                the fronts per target
    RESULT ON THE SEARCH OBJECTIVE AT 10,000 EVALUATIONS (Llama LS still running; arms_curve.json, viz fig 35): share of
    each length's memory range where the method holds the best attainment curve:
                         1K    4K    16K   32K   64K   128K  256K  1M
      Llama  BO          3     13    59    61    71    66    44    41
             BO-span     48    41    35    37    45    54    72    79
             rand        53    46    10    14    23    31    53    67
             NSGA/exact/comp <= 21 everywhere
      Qwen   BO          13    13    39    42    71    71    21    8
             BO-span     42    44    37    24    14    14    41    52
             rand        64    61    38    26    7     13    40    54
             NSGA/exact/comp/LS <= 12 everywhere
    The fixed-length BO wins only inside its targets (16-128K); spanning 1K-1M or sampling random (L, M) targets wins
    outside and stays competitive inside; the length-free lattice (comp) is weak everywhere (as the 2026-09 twin found).
    Held-out documents and RULER still decide (watchdog runs the held-out comparison when Llama LS reaches 200).
    Judged on the whole attainment curve at 1K / 4K / 16K / 32K / 64K / 128K / 256K / 1M by memory third (ARMS_LENGTHS,
    --arms_curve), then held-out documents, then RULER 16/32/64/128K for the winner's picks. Rule: adopt an arm that is
    worse at no length x band and better at >= 1; ties -> the length-free one. Not run yet: Pareto set learning
    (Lin et al. NeurIPS 2022: a model from preference -> Pareto solution; here preference = (L, M)) if the target-
    sampling arms win.

231. IS THE CALIBRATED CHOICE HEURISTIC? REPLAY OF THE FINAL-CHOICE RULES (loo_gate.py verify; user: "what are calibrated
    in 2nd stage? is it heuristic?"). Labelled 16K configs with BOTH seeds (Llama 148 / 10 budgets, Qwen 128 / 9),
    leave-one-budget-out correction (labset.Corrected: weighted linear(log memory, log objective) + ARD GP residual over 8
    allocation features, label noise fixed); choose with seed 1, score seed-0 regret vs the budget's best:
                    Llama low/mid/high  all   runs | Qwen low/mid/high  all   runs
      objective     1.82 1.21 1.23     1.40   0   | 6.10 1.36 0.66      2.71*  0     (* worse than one-seed, CI > 0)
      calibrated    3.15 0.80 0.73     1.48   0   | 0.67 1.35 0.48      0.83   0
      one-seed      2.42 0.80 0.89     1.32  1.8  | 0.67 1.35 0.48      0.83  1.6   (current rule)
      top-3 by cal  2.06 0.94 0.49     1.10  3.0  | 0.67 1.08 0.55      0.77  3.0   (diff -0.22 / -0.07, n.s.)
      top-5 by cal  2.06 0.94 0.60     1.14  5.0  | 0.67 0.84 0.62      0.71  5.0   (n.s.)
    Reading: the correction is not cosmetic -- for Qwen it removes the objective's low-budget blind spot (6.10 -> 0.67
    points) at zero RULER cost; for Llama it hurts the low band alone (3.15) and the seed-1 contest guards that. Verifying
    the top 3-5 by corrected prediction is slightly better but not significantly, at ~1.5x the runs -> current rule kept
    (rule: replace only if not worse in any band and better in >= 1 at <= the runs). 64K / 128K: too few labels with
    both seeds per budget to replay. What remains heuristic: the 8 hand-made features and the labelled set being
    whatever earlier rules selected.

230. STAGE-2 SEARCH METHOD AT EQUAL EVALUATIONS, AND THE BO PICKS AT QWEN 64K / 128K.
    (a) 3 arms from the same seed, batch 50, A100 pool (bo3_candidates.py --arms): per budget box (16K: 19 budgets incl.
    midpoints; 64K / 128K: 10 each), best SEARCH objective among the configs each arm added; "best in" = boxes where
    that arm has the lowest value of the three.
                         16K best-in @800 / @2000    64K @800 / @2000    128K @800 / @2000
      Llama  BO          13 / 14 of 19               7 / 7 of 10         10 / 10 of 10
             NSGA        4 / 3                       2 / 2               0 / 0
             exact       2 / 2                       1 / 1               0 / 0
      Qwen   BO          11 / 14                     4 / 7               7 / 8
             NSGA        2 / 5                       4 / 3               2 / 2
             exact       6 / (1,900 evals: -)        2 / -               1 / -
    WHOLE-CURVE version (user: a loss-memory search must be judged on ALL memory bands and ALL lengths, not at a few
    budgets; bo3_candidates.py --arms_curve): attainment curve (best objective at memory <= m) on a 300-point grid over
    each context's full memory range, % lower than the seed's curve by low / mid / high memory third, and the share of
    the grid where the arm holds the best curve, at 2000 evaluations per arm:
                     16K                    64K                    128K
      Llama  BO      5.5/3.4/2.2  (67%)     5.9/5.2/2.9  (86%)     5.9/4.7/3.8  (95%)
             NSGA    0.0/1.8/1.7  (12%)     0.1/2.4/0.6  (3%)      0.7/2.2/1.0  (1%)
             exact   2.9/1.3/0.4  (6%)      2.4/1.3/0.0  (5%)      1.9/1.2/0.0  (1%)
      Qwen   BO      2.6/1.7/1.7  (52%)     4.9/2.9/1.8  (77%)     4.4/3.2/1.3  (75%)
             NSGA    1.1/1.3/0.7  (15%)     0.0/1.0/0.6  (5%)      0.0/1.0/1.0  (10%)
             exact   1.6/1.1/1.4  (16%)     1.2/1.0/1.3  (14%)     0.9/0.6/0.5  (9%)
    HELD-OUT DOCUMENTS (docs 8-15; each arm's 3 best search-objective configs per budget box at 2000 evaluations, plus
    the seed's 3 best, re-measured; bo3_candidates.py --arms_ho): mean held-out value vs the seed's / boxes best:
                     16K                   64K                   128K
      Llama  BO      +0.0%  9/19 (seed 9)  -3.2%  5/10           -2.9%  5/10
             NSGA    +15.6% 1/19           +16.0% 3/10           +8.9%  3/10
             exact   +2.9%  0/19           +0.0%  0/10           +1.3%  1/10
      Qwen   BO      -0.5%  8/19           -1.0%  5/10           -1.9%  6/10
             NSGA    +0.0%  3/19           +11.6% 0/10           +23.1% 1/10
             exact   +1.3%  3/19           +3.1%  0/10           +1.4%  0/10
    The search-document gains shrink to about a third on held-out documents, and at 16K the BO's gain is ENTIRELY
    winner's curse (Llama +0.0%, Qwen -0.5%): the seed (grid + earlier product) already holds the held-out best at 16K;
    stage 2 finds real improvements only at long context (-1 to -3%). BO still leads every context; NSGA / exact are
    worse than the seed on held-out documents. -> every arm must be compared on held-out documents, not search curves.
    32K, a RULER length the BO never targeted (its acquisition used 16K / 64K / 128K): BO 5.1/2.5/2.3 (65%) Llama,
    3.1/1.9/1.8 (60%) Qwen -- the in-between length is covered because its memory axis lies between the targeted ones.
    ARBITRARY LENGTH (user: "the 2nd search should consider arbitrary length and memory ... can loss-memory space deal
    it too?"): the same curves at lengths no search targeted (ARMS_LENGTHS="4096 262144 1048576", 2000 evals):
                     4K                     256K                   1M
      Llama  BO      1.1/1.0/0.5 (23%)      5.2/3.2/4.4 (81%)      1.7/4.4/4.7 (68%)
             NSGA    0.0/1.6/0.8 (34%)      2.1/1.6/1.4 (10%)      3.4/2.2/2.0 (26%)
      Qwen   BO      0.7/1.4/1.7 (38%)      1.8/1.5/0.8 (49%)      0.0/0.2/0.7 (18%)
             NSGA    0.0/1.5/0.9 (21%)      0.1/0.9/0.6 (19%)      0.7/0.7/0.6 (31%)
    The loss-memory BO serves the lengths it targets and those between them (32K) but not arbitrary ones: at 4K and
    at Qwen 1M it barely improves the seed curve and the length-free NSGA holds more of the range. Reason: memory_L =
    const + W-cost + L x KV-cost, so a (loss, memory) space exists only per L; the union over ALL L of the per-L fronts
    lies inside the (loss, W-cost, KV-cost) front (memory_L is a positive combination of the two costs). A loss-memory
    search covers arbitrary L only by covering every direction L, i.e. by becoming the length-free search.
    Length-free alternative (user: "or use attn / mlp / kv - loss space"): --acq comp = same GP and candidates, EI of the
    attainment SURFACE over a (attention-W cost, MLP-W cost, KV cost) corner lattice (every budget at every length is a
    union of corners), 40 rounds, jobs Llama 1128659, Qwen 1128662 -- judged on the same whole-curve metric at 16-128K.
    BO improves every band of every length and leads on 52-95% of the memory range (most at long context, where KV
    trade-offs dominate); NSGA barely moves the low-memory third; exact is competitive only in Qwen's upper third.
    NSGA = stage 1's own algorithm on the product genes (same GP mean): its subset selection spreads candidates over the
    (wbits, eff_kv) plane, not per budget, so most boxes get few of them; exact (Pareto-algebra model, residual sd 5.6%
    in log) is limited by its model. BO wins on the search objective in every context for both models. The reason
    stage 2 differs from stage 1 is therefore measured, not assumed. Held-out-document check of each arm's top-3 per
    budget is running (save/awq_table/bo3/<m>_armsho, jobs 1128334-41) -- the BO's lower search values could partly be
    winner's curse.
    (b) RULER of the BO picks, Qwen (one seed + grid rule vs split grid, seed 0):
      64K   low +0.00   mid +0.52 [-0.22,+1.30]   high -0.89 [-1.68,-0.11]*   (grid seed 1 at 9/10 budgets so far)
      128K  low +3.24 [+1.59,+4.71]*   mid +1.19 [-0.04,+2.37]   high +1.63 [+0.41,+2.78]*
    Qwen 64K high band FAILS "similar": at 5.698 GiB seed 1 preferred the BO pick (73.4 on seed 0) over the grid pick
    (75.6); objective-only and calibrated picks are also below the grid there (-1.07). At Qwen 64K the rule mostly fell
    back to the grid (low band: BO candidates 44.6-45.7 vs grid 49.2 at 4.294; 64-66 vs 69.2 at 4.996). Llama 64K /
    128K RULER still running.

229. DOCUMENT SELECTION BEYOND IRT, AND TOKEN SELECTION FROM THE LOGITS (irt_docs.py select / tok; user: "aren't there
    other methods to pick better than irt? ... check related works"). Methods from the efficient-benchmarking literature
    against random documents of the same size (same cost), 20 config splits, held-out in-box Spearman with RULER;
    "beats" = better in >= 19 / 20 splits (fixed before the Qwen long cells were read):
      unsupervised (need only the item bank): IRT (tinyBenchmarks), Anchor Points (k-medoids), facility location
        (greedy submodular), greedy fidelity to the 128-doc mean: within +-0.06 of random everywhere; one win (facility,
        Qwen 16K K=16, -0.054); IRT LOSES at Qwen 16K K=8 (+0.043, 0 / 20 splits better).
      supervised (need ~100+ RULER labels of the model): greedy-RULER and mRMR (Bowyer et al. 2026) win at 16K for both
        models (-0.13 to -0.24, 20 / 20) but not at 64K / 128K, and documents chosen with 16K labels transfer badly to
        Qwen 128K (greedy -0.59 / -0.61 vs random -0.64 / -0.65).
      tokens (label-free): scoring only the teacher's near-tie tokens (top-2 margin < 1 nat, ~35% of tokens): Llama
        16K -.50 vs -.34, 128K -.83 vs -.60, but 64K -.59 vs -.68; Qwen worse in every cell (16K -.19 vs -.27, 64K -.49
        vs -.63, 128K -.50 vs -.68).
    DECISION: no method meets the rule (>= 2 wins, no loss, usable for a new model before any benchmark run). The search
    keeps a fixed random document draw (227 protocol). Consistent with Yauney et al. 2025: at small sizes random is
    competitive with micro-benchmark selection methods; the RULER-supervised gains are label- and length-specific.

228. STAGE 2 = BO OVER THE FULL eps-SET PRODUCT (bo3, 50 x 200, genome GP) AT 16K, vs the split grid over the same
    full-budget fronts; RULER@16K seed 0 held-out, three-way one-seed rule (eval64k.py FRONTS=bo3 GRID=split GRID_FX=_full;
    fix: eval64k's selection glob was hard-wired to '*_full', so FRONTS=bo3 silently judged the OLD product -- corrected):
                          low                    mid                    high
      Llama 16K budgets   +3.93 [+2.61,+5.40]*   -0.24 [-0.83,+0.35]    +0.29 [-0.28,+0.93]
      Llama midpoints     +7.31 [+5.16,+9.56]*   +0.38 [-0.51,+1.23]    +0.73 [+0.24,+1.26]*
      Qwen 16K budgets    +0.89 [+0.22,+1.51]*   +1.43 [+0.62,+2.19]*   +0.82 [+0.02,+1.58]*
      Qwen midpoints      +0.00                  -0.02 [-0.81,+0.78]    +0.15 [-0.56,+0.84]
    12/12 cells better-or-similar, 6 significant. The OLD binned product at the same 16K budgets: Llama +1.21 (n.s.) /
    +0.05 / +0.14, Qwen +2.00* / +1.25* / +0.85* -> the full-set BO adds +2.7 points at Llama low, -1.1 at Qwen low.
    Objective-only picks alone are not safe (Llama mid -0.91 [-1.71,-0.14]*, Qwen low +1.20 n.s.); the one-seed rule is
    what turns the search into RULER points. 64K / 128K pending (RULER running).
    METHOD QUESTION (user: a different search than stage 1 needs reasons): 3 arms from the SAME seed, batch 50, A100 pool:
      BO (this run) | NSGA = search.py's NSGA-II + SubsetProblem on genes (attention, MLP, KV member), same GP mean |
      exact = OLS of log objective on the members' stage-1 log losses + pairwise products, enumerated over the product
      of the three stage-1 Pareto fronts (Llama 195 x 129 x 244 = 6.1M), best unmeasured per (context, 20 levels) box.
    Jobs: Llama nsga 1124833 (+4 helpers), exact 1124838 (+2); Qwen nsga 1124841, exact 1124846. Compared at 800 / 2000 /
    10000 evaluations (bo3_candidates.py --arms), then held-out documents, then RULER for the winner's picks.

227. HOW THE DOCUMENT RESULTS ENTER THE SEARCH (scratchpad screen.py on the same banks; in-box Spearman with RULER):
                               L16K   L64K   L128K  Q16K   Q64K   Q128K
      held-out 8x8K docs 8-15  -.43   -.58   -.49   -.32   -.64   -.62     (current)
      held-out 8x8K docs 16-23 -.48   -.63   -.57   -.36   -.63   -.72     -> new held-out set (disjoint from 0-15)
      search 16x4K docs 0-15   -.50   -.64   -.68   -.26   -.61   -.67
    Two-step (EvoPress-style) scoring of the search objective: score docs 0-7 at 4K first (8x4K, 4.4 s), finish docs 8-15
    only for configs in the top quarter of their memory box. The box's 16x4K-best survives that screen in 56/56 boxes
    (all six cells); an 8x2K screen loses it in 4/8 boxes at Llama 64K, so the screen is 8x4K (nested in the objective).
    Expected cost ~5.3 s/config vs 7.9 s (one third less) at the same objective.
    PROTOCOL for the next search (stage 1 and stage 2, third model or any re-run): objective = smargin on docs 0-15 cut to
    4K, nested two-step scoring; shortlist re-measure = docs 16-23 @8K; documents = the fixed random draw (no IRT, no
    RULER-supervised selection). The finished bo3 runs keep 8x8K 0-7 / held-out 8-15.

226. SEARCH-OBJECTIVE SIZE x LENGTH AT MATCHED COST (irt_docs.py decide, banks of the SAME documents cut to 4K / 2K:
    rescore_archive --seqlen 4096|2048 --min_seqlen 8192). In-box agreement with RULER (Spearman, mean over memory boxes;
    * = paired-bootstrap interval vs the current set excludes 0). Cost = A100 s per config (0.9 + 0.109 per 1K tokens).
                          cost   L16K    L64K    L128K   Q16K    Q64K    Q128K
      8x8K 0-7 (current)  7.9    -.39    -.67    -.63    -.22    -.66    -.62
      16x4K 0-15          7.9    -.50*   -.64    -.68    -.26    -.61    -.67
      32x2K 0-31          7.9    -.50*   -.62    -.67    -.22    -.57    -.63
      8x4K 0-7            4.4    -.46    -.68    -.68    -.25    -.58    -.62
      16x2K 0-15          4.4    -.52*   -.70    -.57    -.28*   -.59    -.62
      8x2K 0-7            2.6    -.51*   -.63    -.64    -.27    -.56    -.63
      64x2K 0-63          14.9   -.51*   -.62    -.63    -.20    -.53(worse*) -.62
    Shorter documents rank configs at 16K BETTER than 8K documents (the weight error dominates there and short windows
    see it with less long-range noise). At Qwen 64K (YaRN x2) every 2K set agrees LESS (-.53 to -.59 vs -.66; 64x2K
    significantly worse): 2K windows barely exercise the long-context KV error. 4K keeps it (-.61 / -.63).
    Cost in context (bo3 log): a round = GP fit+predict 45 s + evaluation 67 s on 7 GPUs, so halving the per-config cost
    saves ~25% wall-clock / ~12 GPU-h per model, while RULER judging costs ~500 GPU-h per model; the GPUs also sit idle
    during the 45 s fit (overlapping fit and evaluation is the larger, objective-free saving).
    DECISION (225 rule; Qwen 64K is the cell the 2K sets put at risk and the one least resolvable with 64 labels):
    search objective = 16 documents x 4K (docs 0-15), SAME cost as now; held-out re-measure moves to docs 16-23 @8K
    (must stay disjoint from the search documents). Applies to the next search (third model, or a bo3 re-run if a band
    fails); the finished bo3 runs keep 8x8K 0-7.

225. DOCUMENT-SET DECISION WITH UNCERTAINTY (irt_docs.py decide; user 2026-10-11: "why don't we still decide ... doc
    sampling?"). 222 / 224 reported point estimates only; the differences (0.1-1 RULER point) are the size of the
    label noise, so they could not decide anything. Here every labelled config, label-free document sets only, in-box
    Spearman with RULER (what selection uses) and argmin regret, 95% paired bootstrap (configs resampled inside each
    memory box, 1000) of each set MINUS the current search set (docs 0-7 @8K); noise floor = regret of choosing by the
    other RULER seed. Cost = A100 GPU-s per config.
                          cost   L16K rho / regret     L64K           L128K          Q16K           Q64K           Q128K
      8x8K 0-7 (search)   7.9    -.39 / 2.03           -.67 / 1.28    -.63 / 1.76    -.22 / 1.60    -.66 / 1.27    -.62 / 1.58
      8x8K 8-15 (held-out)7.9    -.44 / 0.95           -.58 / 1.74    -.49 / 1.60    -.32*/ 1.60    -.64 / 2.31    -.62 / 3.51
      16x8K 0-15          14.9   -.42 / 0.89           -.63 / 1.80    -.55 / 1.65    -.27*/ 1.68    -.64 / 1.31    -.64 / 1.54
      32x8K 0-31          28.8   -.44 / 0.95           -.67 / 1.65    -.49 / 1.65    -.29*/ 1.68    -.62 / 1.31    -.65 / 1.39
      128x8K all          112.5  -.51*/ 0.80*          -.63 / 1.79    -.57 / 1.65    -.30*/ 1.68    -.62 / 1.27    -.64 / 1.28
      noise floor                0.44                  -              0.54 (2 box)   0.60           -              -
    (* = interval excludes 0 vs the search set; 223 / 208 configs at 16K, 54-70 at 64K / 128K in 8 boxes.)
    Reading: (1) docs 0-7 are an unlucky draw AT 16K only (Qwen rho significantly weaker than every other set; Llama
    regret 2.03 vs 0.8-0.95, borderline); at 64K / 128K no set differs from them, and the long-context CIs are +-0.2-0.4
    in rho -- with 54-70 labels, differences under ~1 point are not resolvable at any affordable label count.
    (2) 8 -> 16 -> 32 documents raise fidelity to the 128-doc mean (tau .78 -> .86 -> .90) but NOT RULER alignment
    anywhere (all CIs overlap); only 128 documents (14x the cost) beat the search set, and only for Llama 16K.
    DECISIONS (rule: adopt a change only if it is not worse in any of the 6 cells and better in at least one; ties ->
    the cheaper / current option):
      a. selection re-measure = held-out docs 8-15 (8x8K), kept: no larger set is better in any cell.
      b. document CHOICE = a fixed random draw; no IRT (= random at equal size, 222), no RULER-supervised set (224).
      c. stage-2 search method = bo3 (BO over the full eps-set product, genome GP), kept; the running BO keeps docs 0-7
         -- its picks are re-measured on 8-15, and it is re-run only if it fails the split grid in a band.
      d. search-objective SIZE x LENGTH at matched cost (16x4K, 32x2K vs 8x8K; cheaper 8x4K / 8x2K): banks of the same
         documents cut to 4K / 2K are being measured (16K and long committees); same rule, decided when they land.

224. RULER-SUPERVISED DOCUMENT SELECTION IS LENGTH- AND MODEL-SPECIFIC (irt_docs.py transfer). Documents chosen with
    the 16K committee's RULER@16K labels (222), judged on DIFFERENT configs labelled at 64K / 128K (committee_long bank:
    Llama 61 / 45, Qwen 64 / 53 configs; RULER rho after removing memory, more negative = better):
                          Llama 64K   Llama 128K   Qwen 64K   Qwen 128K
      search docs 0-7     -0.609      -0.797       -0.615     -0.590
      random 16           -0.632      -0.804       -0.590     -0.549
      all 128             -0.626      -0.798       -0.597     -0.553
      IRT-16              -0.616      -0.795       -0.581     -0.570
      supervised 8        -0.728      -0.835       -0.559     -0.437
      supervised 16       -0.698      -0.803       -0.581     -0.506
      ridge weights       -0.671      -0.814       -0.588     -0.513
    At long context every document set tracks RULER far better than at 16K (-0.55 to -0.80 vs -0.2 to -0.4: the KV
    allocation dominates there and every document sees it). The 16K-supervised set helps Llama at 64K / 128K but HURTS
    Qwen (128K: -0.44 / -0.51 vs -0.55 for all 128; YaRN changes which documents matter). In-box regret at long context
    is too noisy at these config counts to rank the sets. -> Supervised selection does not transfer across lengths /
    models, so it cannot be one objective for a search that serves 16K-128K budgets. Kept: unsupervised -- more
    documents beat the current 8 at 16K (random 16 / IRT-16 regret 0.87-0.89 / 1.45-1.48 vs 1.37 / 1.69) and are no
    worse at long context; IRT adds nothing over random at equal size. A length-specific supervised set would need its
    own labels at that length (24 design labels at 64K / 128K are too few to select 16 of 128 documents).

223. THE FINAL PICKS TRANSFER TO HELMET AT 64K (user 2026-10-11: "run all helmet tasks for now"). HELMET@64K, all ten
    tasks at HELMET's default sample counts (Recall json_kv; RAG nq / triviaqa / hotpotqa / popqa; Re-rank msmarco; ICL
    trec coarse / fine, banking77, clinic150), score = mean of category means; the final 64K choice (three-way one seed)
    vs the split-grid pick, one budget per band where they differ; paired bootstrap over examples:
                          RULER@64K final / grid   HELMET@64K final / grid   paired [95% CI]
      Llama 5.025 low     60.4 / 57.4              36.5 / 32.9               +3.63 [+1.51,+6.02]*
            5.862 mid     79.7 / 82.3              63.1 / 62.3               +0.82 [-0.55,+2.15]
            6.419 high    83.5 / 82.4              66.0 / 65.6               +0.43 [-0.86,+1.58]
      Qwen  4.294 low     48.0 / 46.2              25.0 / 21.8               +3.26 [+1.50,+4.70]*
            5.231 mid     70.9 / 72.2              52.3 / 50.6               +1.68 [-1.01,+4.24]
            5.698 high    76.2 / 75.2              54.9 / 55.4               -0.46 [-3.29,+2.28]
    The RULER-selected configs are never significantly worse on HELMET at 64K and clearly better at the low budgets of
    both models (Llama low: Recall 16 vs 5, Re-rank 5.2 vs 3.5; Qwen low: RAG 28.0 vs 23.6, ICL 63.5 vs 53.9). In the mid
    band, where the final pick lost on RULER, it is not worse on HELMET. Unlike HELMET@16K for Llama (198), the long-
    context gain transfers.

222. DOCUMENT SELECTION FOR THE STAGE-2 OBJECTIVE (user 2026-10-11: "can't we use better docs selection to measure loss
    like irt sampling in SJ/actquant/subset?"; "keep finding more better way to select samples"; irt_docs.py). Item bank:
    per-document smargin (rescore_archive --per_doc, utils.eval.PER_SEQ) of every RULER@16K-labelled config (Llama 223,
    Qwen 208) on 128 gov_report documents; one factor explains 96.6% / 98.5% of log-loss variance (subset repo: 99.7%).
    20 random config halves: select on one half, score the other (memory-box fidelity to the 128-doc mean; Spearman with
    RULER after removing a cubic in log memory -- more negative = better; winner's-curse optimism in 16K boxes):
                          Llama: fidelity / RULER rho / optimism      Qwen
      search docs 0-7     0.793 / -0.256 / 1.27%                      0.779 / -0.137 / 0.36%
      held-out docs 8-15  0.778 / -0.377 / 0.66%                      0.830 / -0.264 / 0.22%
      random 16           0.862 / -0.361 / 0.38%                      0.892 / -0.205 / 0.08%
      IRT-16 (unsuperv.)  0.880 / -0.365 / 0.29%                      0.894 / -0.194 / 0.10%
      all 128             1     / -0.372 / 0                          1     / -0.214 / 0
      2nd-factor 16       0.834 / -0.416 / 0.45%                      0.859 / -0.278 / 0.20%
      ridge weights, 128  0.870 / -0.490 / 0.20%                      0.840 / -0.350 / 0.23%
      supervised 16       0.763 / -0.555 / 0.98%                      0.772 / -0.403 / 0.83%
    (1) The current 8 search documents are a poor draw (RULER rho -0.26 / -0.14 vs -0.36 / -0.21 for random 16). (2) IRT
    selection = random at equal size: it sharpens fidelity to the bank's main degradation factor, which is NOT what
    RULER ranks on -- even all 128 documents only reach -0.37 / -0.21. (3) The RULER-relevant signal sits off the main
    factor: the 2nd factor alone beats all 128, and documents chosen (or weighted) with RULER labels of OTHER configs
    reach -0.56 / -0.40 on held-out configs. The decision metric -- RULER points lost by picking the lowest-loss config
    in a 16K memory box (held-out configs) -- Llama / Qwen: search docs 1.37 / 1.69, random 16 0.87 / 1.45, all 128
    0.77 / 1.50, ridge 0.65 / 1.12, supervised 32 0.70 / 1.14, supervised 16 0.73 / 0.93, supervised 8 0.63 / 0.79
    (PLS-2 weights: rho -0.64 / -0.77 but regret 1.01 / 1.07 and fidelity 0.29 / 0.03 -- a different objective, not
    used). Risk: a search optimises whatever it is given (finding 84: 4 RULER-chosen
    documents were overfit by the search) -> before adopting, test (a) transfer to 64K / 128K configs and (b) search
    overfitting (documents never used in selection must keep the ranking of the search's own top configs).

221. WHICH COMPONENT MATTERS FOR WHICH RULER TASK KIND (mech_tasks.py; user 2026-10-11: "do we need other long context
    benchmarks ... like showing importance of mlp and attn?"). Every A100 RULER run (seeds 0/1, all dirs; one row per
    config: Llama 223 / 72 / 57 and Qwen 208 / 70 / 57 configs at 16K / 64K / 128K), OLS of each task kind's score on
    six allocation features, converted to RULER points per 0.1 GiB spent on the component (bootstrap 95% CI;
    descriptive -- search / selection outputs, not a randomised design). Attention-W vs MLP-W:
                          16K                 64K                 128K
      Llama retrieval     +5.8 vs +1.7        +13.5 vs +3.5       +13.3 vs +3.7
            QA            +4.2 vs +1.4        +10.5 vs +2.3       +12.0 vs +2.2
            aggregate     +7.0 vs +3.4        +7.7 vs +2.2        +6.2 vs +1.6
            tracking      +7.1 vs +3.3        +7.6 vs +4.7        +7.5 vs +3.4
      Qwen  retrieval     +6.8 vs +0.6        +13.2 vs +1.9       +14.5 vs +1.5
            QA            +8.9 vs +0.1        +10.5 vs +1.6       +9.6 vs +1.2
            aggregate     +8.1 vs +2.3        +12.8 vs +1.8       +8.4 vs +1.0
            tracking      +8.7 vs +1.2        +16.2 vs +2.6       +18.2 vs +2.7
    (all attention and MLP slopes positive, CIs exclude 0 except Qwen QA MLP @16K). On every RULER kind, memory on
    attention weights buys 2-70x more than on MLP weights, and the attention value roughly doubles from 16K to 64K / 128K
    -- the mechanism behind the split's gain (212) and the RULER-optimal attention share (190, 197). MLP is relatively
    most valuable for aggregation / tracking (attention:MLP ~2:1 for Llama at 16K vs ~3.4:1 for retrieval). KV slopes are
    unstable at 16K (tiny KV share of memory) and mixed at long context (Qwen K bits +12 to +29 per 0.1 GiB on retrieval
    at 64K / 128K; V bits negative given K). Since every RULER kind favours attention, the cases where MLP precision pays
    have to come from other task types -- HELMET@16K already showed the RULER-optimal attention share does not help Llama
    on re-rank / ICL (198) -> a reduced HELMET set (json_kv, nq, hotpotqa, msmarco, banking77, clinic150) at 64K is the
    planned long-context check. (fig 30)

220. STAGE 2 IS A SEARCH OVER THE FULL STAGE-1 EPS-SETS, WITH A GENOME SURROGATE (user 2026-10-10/11: "why are current
    2nd stage use only small set of bins? i didnt ask that"; "why don't we consider the entire epsilon pareto frontiers
    of 1st search?"; "why don't we use genomes or pls inputs?"). The binned product (gf3_product: best member per
    0.1-bit attention / 0.25-bit KV bin, MLP greedily filled, ~2.3k configs) replaced the search the user asked for and
    is retired as the stage-2 method. New: tests/elite_search.py --sampler bo3 = BO over attention-W x MLP-W x KV
    eps-sets (every member of the re-scored 10% bands; Llama 2,447 x 3,204 x 2,158 = 1.7e10 triples), 50 x 200.
    Surrogate input chosen offline (surrogate_inputs.py; 3.3k / 3.5k joint configs measured with the stage-2 objective,
    3-fold, GP Matern-5/2): in-box Kendall tau / top-5 recall / RMSE(log) / 95% coverage
                       Llama                          Qwen
      summary (6-d)    0.925 / 0.60 / 0.0173 / 0.94   0.929 / 0.56 / 0.0142 / 0.95
      genome           0.933 / 0.62 / 0.0158 / 0.94   0.942 / 0.66 / 0.0116 / 0.95
      pls5 / 10 / 20   0.911-0.925 / 0.50-0.56        0.907-0.926 / 0.42-0.52
      summary + pls10  0.927 / 0.62 / 0.0168          0.936 / 0.60 / 0.0128
      per-part PLS     0.926 / 0.62 / 0.0168          0.938 / 0.56 / 0.0127
    The full genome (isotropic kernel on standardised per-layer choices) is best on every criterion for both models;
    PLS projections lose information. bo3 therefore uses the genome GP; candidates per round = random triples + one-part
    swaps of the near-curve configs; acquisition = attainment-curve EI per (context 16K/64K/128K, memory stratum).

219. GPTQv2 TABLES: GOOD ON UNIFORM ARCHS, NOT ON MIXED ONES -> QUANTIZER TRACK STOPPED (quant/gptq_table.py
    --calib_mode gptqv2 / gptqv2mix; user 2026-10-10: "is it worthy for now to use other quantizer?"). wikitext2 PPL:
                                  Gemma-3-12B (FP16 25.0)                       Llama-3.1-8B (FP16 7.22)
                                  W2     W3     W4     mix3.0  mix3.2          W2     W3     W4     mix3.0  mix3.2
      AWQ table                   4900   36.4   35.0   80.0    110             324    9.15   7.57   11.9    10.3
      GPTQ fp16-in (original)     2244   244    27.9   -       -               17125  9.55   7.55   -       -
      GPTQv2 per bit              107    36.3   32.0   57.1    45.2            60.7   9.51   7.55   23.9    14.5
      GPTQv2 mixed-context        95.6   49.0   44.7   56.9    51.4            59.5   14.8   13.3   17.3    16.0
    (GPTQv2 per bit: inputs from the path with every upstream linear at the same b bits, W' = W + W (C - H~)(H~ + d)^-1,
    exactly GPTQv2's objective on uniform archs; a first build with W' = W C (H~ + d)^-1 ridge-shrank W and made W4
    worse, fixed. Mixed-context: (C, H~) summed over 3 random mixed upstream contexts.) A table entry can only assume
    ONE upstream context: per-bit is right for uniform archs and wrong for mixed ones (Llama 23.9 vs AWQ 11.9); the
    marginalised context helps mixed archs a little but costs the uniform ones (Llama W4 13.3). On Llama every GPTQv2
    table loses to AWQ on the mixed archs a mixed-precision search produces; on Gemma it beats AWQ (AWQ is weak there).
    The quantizer is a backend, not the contribution, and one quantizer for every model keeps the cross-model claim
    clean -> stopped; GPTQv2 for Gemma is future work. Third model: one AWQ handles (user's choice).

218. THIRD MODEL READINESS: NEITHER TABLE QUANTIZER IS USABLE BELOW 4 BITS ON GEMMA-3-12B (quant/gptq_table.py check;
    the search process is settled, so the cheap first step toward the third model). wikitext2 PPL, uniform bits:
                          FP16 25.00     W4        W3        W2
      AWQ table                          35.04     36.44     4900
      GPTQ table (FP16 in)               27.88     244.3     2244
    AWQ is weak on Gemma even at 4 bits (+40%, the Gemma3 (1 + w) RMSNorm offset is already handled); the FP16-input
    GPTQ table is good at 4 bits (+12%) but collapses at 3 / 2 bits, as on Llama (W2 17,125): it is ORIGINAL GPTQ with
    every layer calibrated on clean FP16 inputs -- not GPTQv2 (its asymmetric quantized-vs-FP input term is zero by
    construction; the old docstring's "like GPTQv2" overstated it, corrected) -- so nothing corrects upstream error. A mixed-precision search over {2,3,4} needs entries
    that stay usable at 2-3 bits -> next: a GPTQv2-style table (asymmetric calibration: quantized-path inputs, FP16
    targets), per bit level.

217. HALVING THE CALIBRATION LABELS IS NOT FREE (user 2026-10-09: "why does it take so long?"; offline, no GPU).
    At 64K / 128K the calibration uses 24 design labels in two rounds (12 cold-start + 12 plausible-set). What-if: refit
    on round 1 only (labset LABSET_ROUNDS=1, gf3_select GF3_OUT=r1) and compare the calibrated pick per budget with the
    24-label pick (sanity: a 24-label refit reproduces 10/10 picks). Same pick with 12 labels: 64K Llama 1/10, Qwen
    0/10; 128K Llama 2/10, Qwen 1/10. Where the differing 12-label pick happens to be measured (7 budgets), RULER seed 0
    vs the 24-label pick: +2.0, -0.2, +1.6, +1.6 (64K), -2.2, -2.4, -3.6 (Llama 128K). The second round moves the
    calibrated choice at almost every budget, so 12 labels have not converged; the remaining picks are unmeasured.
    -> keep 24 labels per length; the cost cut has to come from elsewhere (AWQ cache, A100-40GB pool).

216. NO K/V SPLIT NEEDED AT LONG CONTEXT EITHER (user 2026-10-08: "do we split k/v dims, bits?"; kv_share_mk.py /
    kv_share_eval.py N_TOKEN=65536, chain_kvshare64.sh). K and V are searched jointly in ONE KV front (per-layer K / V
    bits, groups and ThinK channels chosen independently, one objective); the front almost never gives V more bits than
    K. 195 showed at 16K that the uncovered direction is worse; here at 64K, where the KV share of memory is larger: on
    top of the final 64K choice, one quantum moved between K and V bits (alternate layers, +-1 bit) or between K and V
    kept channels (16 more pruned in alternate layers of one tensor, the other un-pruned), memory <= base, every other
    budget; RULER@64K seed 0 paired vs the base (fig 27):
                      Llama                                   Qwen (YaRN x2)
      V->K bits       +0.07 [-1.18,+1.35] (2 budgets)         -1.56 [-3.12,+0.09] (3)
      K->V bits       -0.77 [-2.00,+0.48] (3)                 -8.04 [-9.38,-6.66]* (5; low band -13.7*)
      V->K channels   +0.48 [-0.31,+1.31] (5)                 -1.63 [-3.00,-0.20]* (4)
      K->V channels   +0.80 [-0.08,+1.65] (5; low +1.6* on 2)  +0.01 [-1.47,+1.44] (4)
    No move improves both models; taking bits from K is a large loss for Qwen. Llama's small low-band gain appears for
    channel moves in BOTH directions (spreading the pruning over alternate layers), so it is a within-KV per-layer
    effect on two budgets, not a K/V balance error. -> the KV front's K/V balance is right at 16K and 64K; no K/V split
    in stage 1 and no K/V-share axis in stage 2 (unlike attention / MLP, 187/212).

215. THE FULL STAGE-1 BUDGET DOES NOT CHANGE THE RESULT (user 2026-10-08: "why did you use early stop instead of 200 full
    iteration?"; chain_full.sh). Every stage-1 search resumed without early stop to the full budget (combined W 200,
    attention / MLP groups 100, KV 200; in-sample front drops 0.3-3.2% mean), re-scored with smargin, and the WHOLE 16K
    stage 2 rebuilt from those fronts (gf3_product / split_grid / split_grid_pick / gf3_select FRONTS=full): new product
    (Qwen shares 99 of 2,450 configs with the old one), new split grid (new KV anchors), held-out-doc objective, the same
    16K labels, three-way one-seed rule; held-out RULER@16K seed 0, judged against the split grid over the SAME fronts:
                              Llama                        Qwen
      objective only          +1.37 / -0.81 / -0.25        -2.20* / +1.25* / +0.48
      calibrated              -0.68 / -0.47 / +0.14        +2.00* / +1.02* / +0.65*
      final (three-way)       +1.21 / +0.05 / +0.14        +2.00* / +1.25* / +0.85*
    Absolute levels match the early-stopped build (final low / mid / high: Llama 61.8 / 88.8 / 92.1 vs 61.2 / 88.7 / 92.2,
    Qwen 79.5 / 89.1 / 90.8 vs 80.7 / 89.1 / 91.1; split grid Llama 60.6 / 88.8 / 91.9 vs 60.0 / 88.9 / 91.9, Qwen
    77.5 / 87.8 / 90.0 vs 77.9 / 87.7 / 89.5). The extra iterations lower the in-sample objective but not held-out
    RULER: the early-stop rule (front gain < 2% over 20 iterations) lost nothing here, and the success criterion holds
    on both builds (better-or-similar in every band; Qwen significantly better in all three on the full-budget build).

214. YaRN CONTROL FOR QWEN (user 2026-10-07: "didn't we use yarn in previous qwen 64/128k results?" -- no: the May
    runs had no rope_scaling, max_position 32768). Same configs (64K / 128K grid picks idx 0 / 4 / 8), RULER seed 0, with
    vs without --rope_yarn (x2 at 64K, x4 at 128K), task-split runs m_rot_a100_noyarn_tk*:
      64K   budget 4.294 / 5.231 / 6.166 GiB:   YaRN 41.9 / 69.9 / 77.4    no YaRN 27.0 / 60.3 / 67.5
      128K  budget 4.653 / 5.869 / 7.083 GiB:   YaRN 19.0 / 58.7 / 66.6    no YaRN  8.1 / 26.1 / 27.0
    YaRN is needed beyond Qwen's native 32K (+10-15 at 64K, +11-40 at 128K); without it the 128K scores sit near the
    May numbers (~18%). Every Qwen 64K / 128K result here (both grids, all rules) uses YaRN, so comparisons are like for
    like. Llama-3.1 is native 128K (llama3 rope scaling in its config) and needs nothing.

213. A COARSE GRID OVER THE SPLIT FRONTS IS THE REAL BASELINE (user 2026-10-07: "you have to use grid results over split
    version, not combined results"; split_grid.py, split_grid_pick.py, eval64k.py / gf2_s0_eval.py GRID=split). The grid
    rule of tests/anchor_grid.py applied to the two group fronts: attention-W front 9 levels (2.0 .. 4.0 raw bits) x
    MLP-W front 9 levels x the 13 KV anchors of the old grid = 1,053 configs, objective on the search documents, per
    budget the best within +-0.5% (else the best that fits). No benchmark labels. Held-out RULER seed 0, low / mid / high:
                                    vs split grid                              (vs combined grid)
      Llama 16K   final             +1.2  / -0.1  / +0.3                       (+3.1* / +2.3* / -0.1)
      Llama 16K midpoints           +5.3* / +0.4  / +0.8*                      (+9.4* / +4.5* / +0.1)
      Llama 64K   two-way           -0.6  / -1.5* / +0.3   three-way +1.0 / -0.7 / +0.6
      Llama 128K  two-way           +6.5* / -1.7* / +0.3   three-way +6.5* / +0.0 / -0.3   (vs combined grid three-way
                                                                                          +9.2* / +1.8* / +0.5)
      Qwen  16K   final             +2.8* / +1.3* / +1.6*                      (+5.9* / +0.5 / +0.3)
      Qwen  16K midpoints           three-way +0.5 / +0.2 / +0.4
      Qwen  64K                     two-way +1.3 / -0.5 / +1.4    three-way +1.3 / -0.8 / +1.4*
      Qwen  128K                    two-way -1.0 / -0.7 / +0.1    three-way +0.3 / +0.4 / +0.4   (three-way vs combined
                                                                                                  grid +10.7* / +2.5* / -0.1)
    (two-way = one RULER seed between the objective-only and the calibrated pick where they differ; three-way = the
    split-grid pick is a third structured candidate in the same one-seed choice, finding 193.) Most of the gain over the
    combined grid comes from the split fronts themselves (212): a coarse grid over them is already strong (Qwen 128K low
    band 44.3 vs 33.9 for the combined grid). The two-way rule loses to it in the Llama mid band at 64K and 128K; with
    the split-grid pick as a third candidate EVERY cell is better-or-similar: 2 models x 4 settings x 3 bands = 24 cells,
    8 significantly better, none worse (Llama 128K mid: the one seed chose the split-grid pick at every mid budget).
    The success criterion holds against the split grid at 16K, at never-benchmarked budgets, at 64K and at 128K.

212. SPLIT vs COMBINED FRONTS, EVERYTHING ELSE EQUAL (user: "so splitting attn and mlp in search shows better than
    combining?"; gf3_product.py W_SOURCE=combined, chain_comb.sh). The SAME stage 2 -- product per budget, objective on
    held-out documents, objective-only / calibrated choice -- built from the combined W front (14 candidates per budget:
    each KV level x the lowest-objective combined-W member filling the remaining W memory) instead of the attention-W x
    MLP-W group fronts (~200 per budget). Stage-1 cost matched (Llama 7,834 vs 3,506 + 3,500 evaluated, Qwen 4,900 vs
    2,425 + 2,450). Held-out RULER@16K seed 0 vs the (combined) coarse grid, low / mid / high:
                                         Llama                         Qwen
      combined front, objective only     -0.15 / -0.60 / -0.32          -1.09 / -1.04* / -0.49
      combined front, calibrated         +1.12 / -0.56 / -0.25          -1.13 / -0.70  / -0.09
      split fronts, objective only       +3.88* / +1.52* / -0.54        +1.30 / +0.51  / -0.49
      split fronts, calibrated           +1.92* / +2.30* / -0.13        +5.88* / +0.45 / +0.46
    With the combined front the stage-2 machinery cannot beat the grid anywhere (the grid IS a coarse version of this
    product); with the split fronts it does. The gain comes from the split: it makes the attention / MLP share an explicit
    coordinate that the product enumerates, and the combined W search never sampled the attention-heavy side (187).
      combined front, one seed           +1.12 / -0.60 / -0.25          -1.09 / -0.70  / -0.09
    (Judge fixes: gf2_s0_eval matched archs by raw JSON string and required seed 1 for single-rule sets, which had hidden
    the combined rows; and a one-seed rule whose candidates are the SAME config needs no seed 1 -- the agreeing budget
    had been dropped from the band mean (Llama combined low band read 51.1 instead of 59.2). eval64k.py had the same
    guard; its results did not change.)
    The harder baseline -- a coarse grid over the SPLIT fronts (split_grid.py: 9 attention x 9 MLP x 13 KV anchors) -- is
    running at 16K / 64K / 128K.

211. NO GATE: ONE SEED WHERE THE RULES DISAGREE (user 2026-10-07: "using gate to switch tie or obj only seems heuristic").
    Tried first: labset.Additive -- RULER = b0 + b1 log objective + f(log memory) GP + g(allocation features) ARD GP,
    sizes by REML, so that g -> 0 (= objective-only) when the labels do not support an allocation effect. v1 (g sees the
    objective) re-learned the budget trend; v2 (objective linear only) still kept g large for Llama (s_alloc 20 at 64K,
    10 at 128K). LOO within-budget rank accuracy is 1.00 for all three models on Llama 64K/128K (17-25 decisive pairs):
    24 labels cannot tell whether Llama needs the correction, so a gate, REML or model averaging would all decide with
    no evidence. Adopted instead: both rules propose; where they pick the same config nothing runs; where they differ
    ONE RULER seed (s1) on both picks decides (finding 193: one seed among a few structured candidates ~ zero regret).
    Disagreeing budgets 6-9 of 10 -> 12-18 runs per model and length. RULER@128K seed 0 vs the 128K combined grid:
                          Llama                       Qwen (YaRN x4)
      objective only      +8.5* / -1.1 / -0.4         +8.7* / +1.1 / -0.6
      calibrated          +9.0* / -0.5 / +1.1         +8.6* / +1.4 / -0.4
      one seed            +9.2* / +0.2 / +1.1*        +9.5* / +1.4 / -0.4
    Better-or-similar in every band at every length for both models against the combined grid (superseded as the
    baseline by the split grid, 213).

210. RULER@64K, BOTH MODELS (finding 207's procedure; RULER@64K seed 0 vs the 64K coarse grid, low / mid / high):
                                              Llama                       Qwen (YaRN x2)
      objective (held-out docs) alone         +8.55* / +0.03 / -0.00      +2.10* / +2.22* / +1.67*
      calibrated (24 design labels)           +8.55* / +0.65 / -1.19*     +3.82* / +0.39 / +1.25*
      one RULER@64K seed between the two      +8.55* / +0.42 / -0.50      +3.82* / +2.10* / +1.67*
      gated (loo_gate.py, DESIGN labels only: Llama 1.00 vs 1.00 tie -> objective; Qwen 0.85 vs 1.00 -> calibrated)
                                              +8.55* / +0.03 / -0.00      +3.82* / +0.39 / +1.25*
    The same stage 2 (group fronts, product at the length's budgets, held-out-document objective, 24 design labels,
    gate) is better-or-similar than the grid in every band at 64K for both models, and better in 4 of 6 cells; with
    one seed of RULER@64K per budget (2 runs) Qwen is better in all three bands. Gains are larger than at 16K where
    the grid is weakest (Llama low band +8.6 vs +1.9-3.9 at 16K): the KV share of memory grows with context, and a
    fixed W/KV grid misallocates more. The gate's tie rule (equal LOO ranking -> the simpler objective-only model)
    matters for Llama: its correction ranks the labels equally well but extrapolates badly at the high budgets.

209. RULER@64K, LLAMA (finding 207's setup; 24 design labels in 2 rounds, selection over the 64K product, RULER@64K
    seed 0 vs the 64K coarse grid, low / mid / high):
      objective (held-out docs) alone         +8.55* / +0.03 / -0.00     (low: 53.0 vs 44.5)
      calibrated (24 labels)                  +8.55* / +0.65 / -1.19*
      one RULER@64K seed between the two      +8.55* / +0.42 / -0.50
    The objective alone is better-or-similar in every band at 64K (same Llama pattern as 16K, 206). The 24-label
    correction over-predicts the high-KV configs it moves to at the top budgets (6.974: predicted 85.7, measured 83.3;
    6.696: 84.9 / 82.0) -> -1.2 in the high band. GATE (loo_gate.py): on the labels at that length, compare the LOO
    within-budget pairwise ranking accuracy (the quantity selection uses) of linear(objective, memory) vs the correction:
      Llama 16K 0.91 vs 0.93 (corrected) | Qwen 16K 0.82 vs 0.94 (corrected) | Llama 64K 0.97 vs 0.93 (LINEAR) |
      Qwen 64K 0.89 vs 1.00 (corrected; partial labels)
    -> the gate picks the objective alone exactly where it was the better choice (Llama 64K) and the correction where
    the objective is biased (Qwen). LOO log density instead prefers the correction everywhere (the linear model's
    cross-budget level fit is poor, which the per-budget argmax never uses). (Llama 64K here includes the selection
    rounds' seed-1 labels; with design labels only the gate is checked again when Qwen's 64K runs finish.)

208. NEVER-LABELLED BUDGETS (chain_mid.sh; gf3_product.py BUDGET_SET=mid, gf3_select.py BUDGET_SET=mid, eval64k.py).
    The 9 midpoints between neighbouring 16K budgets per model: product rebuilt there (Llama 2,173 / Qwen 2,389
    configs), objective on held-out documents, the correction fitted on the EXISTING 16K labels only (no run at these
    budgets); baseline = the lowest-objective coarse-grid config that fits (grid uses 98.6-100% of each budget, ours
    99.8-100%). Held-out RULER@16K seed 0 vs grid (low / mid / high):
                                              Llama                       Qwen
      objective (held-out docs) alone         +7.85* / +3.80* / -0.43     +3.98* / +0.86 / +0.18
      calibrated, no new run                  +9.42* / +3.03* / +0.09     +5.14* / +0.97 / +0.38
      one RULER seed between the two          +9.42* / +4.46* / +0.09     +5.14* / +0.97 / +0.38
    The calibrated selection transfers to budgets it never saw: better in the low and mid bands, similar in the high
    band, for both models, without a single benchmark run at those budgets -- the 'any memory budget' requirement of
    the selection stage holds for the final procedure (finding 200 showed it only for the hand-level choice).

207. THE SAME STAGE 2 AT RULER@64K (setup, running). Nothing is re-searched: stage-1 group fronts and the objective are
    length-free (gov_report 8K documents); only memory is length-dependent. gf3_product.py N_TOKEN=65536: budgets keep
    the 16K budgets' relative position inside the anchor grid's memory range at 64K (Llama 4.747-7.254 GiB, Qwen
    4.294-6.400), product 1,550 / 1,959 configs, objective on held-out documents; coarse-grid baseline at 64K = the
    lowest-objective anchor-grid config that fits each budget (grid_picks.csv), RULER@64K seed 0. Calibration starts
    cold (no 64K labels): 3 objective-best configs (lowest / middle / highest budget) + 9 by max variance under the 16K
    correction's kernel (space-filling in its metric), RULER@64K seed 1; then the usual plausible-set design round,
    refit, select (gf3_select.py N_TOKEN=65536). Qwen2.5 runs RULER@64K with YaRN x2 (correlation.py --rope_yarn,
    both load paths; checked: attention scaling 1.139 / inverse frequencies / 4 at x4, as transformers computes for
    the model card's setting). RULER@64K costs ~10.4 s per sample (~2 h per config, A100).

206. HOW MANY DESIGN LABELS (calib_design_sim.py; offline over the labelled pool: Llama 148 / Qwen 128 configs with
    the held-out-document objective, RULER s1 revealed when a config is labelled, s0 judges; selection among the pool's
    configs per budget). Start = the objective-best config at the lowest / middle / highest budget (3 labels), then
    the design rule (plausible set, max GP variance) vs uniformly random labels (5 orders). Held-out s0 vs grid:
      Llama   objective only            +3.88 / +1.96 / -0.54
              design k = 10 / 30 / 60   +3.88 / +1.96 / -0.54   +4.50 / +1.98 / -0.75   +3.15 / +2.16 / +0.02
              random k = 10 / 30 / 60   +0.32 / +1.34 / -0.57   +0.37 / +1.45 / -0.12   +2.87 / +1.72 / -0.13
      Qwen    objective only            +1.20 / +0.22 / +0.00
              design k = 6 / 10 / 30    +4.10 / -0.19 / +0.00   +4.64 / +0.15 / +0.00   +6.63 / -0.01 / +0.00
              random k = 6 / 10 / 30    +3.32 / +0.19 / +0.06   +3.96 / +0.09 / +0.03   +4.40 / +0.59 / +0.20
    Design labels are SAFE where the objective is already right (Llama keeps the objective's level for every k; random
    labels pull its low band down to +0.3) and EFFICIENT where it is biased (Qwen: 10 design labels recover +3.4 of the
    +4.8 low-band correction that all 128 labels give, 30 recover all of it; random needs > 40). -> calibration =
    ~10-30 design-chosen RULER runs (one seed) per model / context length.

205. CALIBRATION DESIGN FIXES THE EXTRAPOLATION (gf3_design.py -> 12 labels per model; refit on every label incl. the
    measured product members, LABSET_PRODUCT=1 -> gf3sel4; Llama 140 / Qwen 123 labels). Held-out RULER@16K seed 0 vs
    grid (low / mid / high), selection over the full product with NO per-budget benchmark run:
                                              Llama                       Qwen
      calibrated, labels at the pick's KV     +2.81* / -2.18* / +0.15     +5.32* / +0.13 / +0.08     (204)
      calibrated, + design labels             +1.92* / +2.30* / -0.13     +5.88* / +0.45 / +0.46
      one RULER seed: {objective, calibrated} +3.11* / +2.30* / -0.13     +5.88* / +0.45 / +0.26
      ref curve K=3 (4 runs / budget)         +3.71* / +2.17* / -0.13     +5.04* / +0.74 / +0.14
    The Llama mid-band failure is gone (-2.18 -> +2.30, = the benchmark choice); Qwen is the best no-benchmark result so
    far. The learned correction now uses only memory, ATTENTION bits and the objective (every K / V / keep length-scale
    at the bound): the KV direction the old model extrapolated along carries no correction once labelled. Llama's low
    band is 1.8 below the benchmark choice (4.168-4.527: the extreme budgets, where the one-seed choice between
    neighbouring candidates still helps). -> the calibrated full-product selection is better-or-similar than the grid
    in every band for both models without per-budget benchmark runs; how many design labels it needs from scratch is
    the next question (calib_design_sim.py).

204. HELD-OUT-DOCUMENT OBJECTIVE + WHERE THE CALIBRATION FAILS (ho_check.py, gf3_select.py LABSET_PROXY=ho -> gf3sel3;
    product and labelled set re-measured on gov_report docs 8-15). Split-half reliability of the objective over the
    product, within budget: Kendall tau (docs 0-7 vs 8-15) 0.81 Llama / 0.93 Qwen; the BO picks lose a further 6% /
    4.7% on the held-out documents relative to every other config (the search's documents carry its optimism).
    Held-out RULER@16K seed 0 vs grid (low / mid / high), no per-budget benchmark run unless stated:
                                              Llama                       Qwen
      objective (held-out docs) alone         +3.88* / +1.52* / -0.54     +1.30  / +0.51 / -0.49
      calibrated (held-out-doc labels)        +2.81* / -2.18* / +0.15     +5.32* / +0.13 / +0.08
      one RULER seed: {objective, calibrated} +3.44* / +1.96* / -0.04     +5.32* / +0.88 / -0.49
      ref curve K=3 (4 runs / budget)         +3.71* / +2.17* / -0.13     +5.04* / +0.74 / +0.14
    (1) With the optimism removed, the objective alone over the full product nearly matches the benchmark choice for
    Llama (as 201 predicted) but not for Qwen (its attention bias needs the correction). (2) The calibrated choice is
    right for Qwen and badly wrong in Llama's mid band: 4.706 predicted 88.0 / measured 78.2, 4.886 92.5 / 83.7 -- both
    at HIGH KV levels with 4-bit attention, i.e. MLP squeezed. Every label so far sits at the BO pick's KV allocation
    (attention-share shifts, curve points), so the correction extrapolated along the KV-level axis of the product, where
    it had no data, and its argmax went exactly there (winner's curse of a fitted model). (3) Two structurally different
    proposals + one RULER seed is better-or-similar in every band for both models at 2 runs per budget.
    -> the calibration labels must span the directions the selection varies. Calibration DESIGN (gf3_design.py): per
    budget the plausible set (upper bound >= best lower bound, +-2 sd), then greedy maximum GP posterior variance inside
    it; 12 labels per model (they land on both ends of the KV-level axis and at the attention extremes). RULER s1 + s0
    running (jobs 1084308-311); then refit on all labels and reselect (LABSET_PRODUCT=1 -> gf3sel4).

203. STAGE 2 OVER THE FULL GROUP-FRONT PRODUCT, NO BENCHMARK IN THE LOOP (gf3_product.py / gf3_select.py; user: "why do
    we not search on the full w kv product?"). Per budget every (KV-front level x attention-front level) pair, MLP-front
    member filling the remaining W memory (Llama 2,269 / Qwen 2,449 configs, + the BO pick), stage-2 objective
    measured on all (A100). Selection without any per-budget benchmark run; held-out RULER@16K seed 0 vs grid
    (low / mid / high; * = paired CI excludes 0):
                                              Llama                     Qwen
      proxy-best over the product             +2.59* / -0.54 / -0.38    -0.63 / -0.17 / -0.49
      calibrated (labels: correlation proxy)  +3.57* / +0.84 / +0.18    +4.18* / +0.60 / -0.27
      calibrated (labels: search protocol)    +2.05* / +0.34 / +0.12    +4.79* / +0.60 / -0.06
      ref: curve K=3, one RULER seed chooses  +3.71* / +2.17* / -0.13   +5.04* / +0.74 / +0.14
      ref: hand + curve + product picks       +4.50* / +2.41* / -0.13   +5.24* / +1.04* / +0.07
    (1) The proxy alone returns the BO pick at 7/10 (Llama) and 9/9 (Qwen) budgets: no product member beats the pick's
    objective, so the full product inherits the pick's mid-band loss. (2) The calibrated choice is better-or-similar
    everywhere (both models) but below the one-seed benchmark choice in Llama's mid band, and its predictions are
    optimistic (4.706: predicted 87.5, measured 82.2 -- an argmax over ~200 candidates of a fitted model).
    WHY THE PICK WINS ON THE PROXY: two measurements of the same objective (the search protocol vs correlation_eval's
    spec of the same metric, same 8 documents, A100) disagree per config with log-ratio sd 0.061 / 0.032, within-budget
    Kendall tau only 0.56 / 0.50 -- and the BO picks sit +0.118 / +0.076 (log) worse under the second measurement vs
    +0.016 / +0.036 for every other config. The pick is the argmin over ~10^4 evaluations of ONE measurement, so its
    value carries the selection's optimism (the proxy-side winner's curse, as 161/174 were on the benchmark side).
    Selecting by the second measurement instead of the first, among the labelled candidates: seed-0 RULER 81.91 vs
    80.96 (Llama), 85.85 vs 84.82 (Qwen); best possible 82.78 / 87.87.
    -> selection must use an objective value that the search did not optimise. Test running: the whole product and the
    labelled set re-measured on HELD-OUT documents (gov_report docs 8-15, same protocol; rescore_archive --n_sample 16
    --doc_ids 8..15 -> <gf3>/proxy_ho), then proxy-best / calibrated selection on the held-out values.

202. HOW MANY BENCHMARK LABELS THE CORRECTION NEEDS (calib_size.py; same data as 201). Labels = seed-1 RULER of every
    candidate at k budgets only; every budget is then chosen by the model; held-out seed 0 vs grid (low / mid / high;
    k = 2 / 3 / 5: mean over 6 random budget subsets).
      plain GP (201's model)        Llama k=1 -10.2 / -0.5 / -0.4, k=3 -4.3 / -0.2 / -0.5  -> worse than the proxy:
                                    away from the labels it reverts to a constant and loses the proxy's ordering
      proxy-anchored (linear in proxy + memory, GP residual decaying to 0 away from labels):
                         Llama                                     Qwen
        k=0 (proxy)      +3.81 / +2.13 / -0.45                      +1.33 / +0.56 / -0.21
        k=1  (~8-10 runs)+3.81 / +1.46 / -0.43                      +4.11 / +0.33 / -0.18
        k=2  (~16-20)    +3.58 / +1.92 / -0.36                      +3.29 / +0.53 / -0.32
        k=5  (~40-50)    +3.30 / +2.12 / +0.13                      +5.27 / +0.62 / -0.16
        k=10 (all)       +3.71 / +2.11 / -0.00                      +5.74 / +0.50 / -0.12
    With the proxy as the model's mean, the correction is safe when the proxy is already right (Llama stays at the
    proxy's level for every k) and a single labelled budget (~8 RULER runs) recovers most of Qwen's bias (+1.3 ->
    +4.1 low band); ~5 budgets recover all of it. -> calibration cost ~10-40 benchmark runs per model / length,
    spent once, no benchmark in the search loop.

201. PROXY + LEARNED CORRECTION OVER THE GROUP-FRONT CANDIDATES (cokrig_offline.py; offline, existing data). Every
    candidate measured on A100 on both seeds (BO picks, rule-built shifts, group-front curve points v1/v2, 3-point
    candidates; Llama 102 / Qwen 84 configs). GP on RULER seed 1 over (log memory, attention / MLP / K / V bits, K / V
    keep, log proxy), ARD Matern, binomial noise fixed per point; pick per budget by posterior mean; judge seed 0 vs
    grid (low / mid / high):
                         Llama                                  Qwen
      GP, leave-budget-out  +3.81* / +2.13* / +0.40            +5.03* / +0.50 / -0.12
      GP, all budgets       +3.81* / +2.13* / -0.45            +5.03* / +0.50 / -0.12
      raw seed-1 argmax     +3.47* / +2.23* / -0.13            +5.57* / +0.81* / -0.02
      PROXY-best only       +3.81* / +2.13* / -0.45            +1.33  / +0.56 / -0.21
      BO pick               +1.12  / -0.54  / -0.38            -0.63  / -0.86* / -0.49
      learned length-scales: Llama -> proxy (4.8) and k_keep (3.8), every other feature off;
                             Qwen  -> proxy (3.7) and ATTENTION bits (5.1), every other feature off.
    (1) Once the candidates come from the group fronts, the PROXY ALONE selects as well as the benchmark for Llama:
    the BO pick's loss came from the candidate set (the combined W front had no attention-heavy members), not from the
    proxy's ranking. (2) For Qwen the proxy alone keeps a low-band bias (+1.3 vs +5.6); the model finds the one
    direction that carries it (attention bits) by itself, and the correction transfers to unseen budgets (leave-out =
    all). So the benchmark is needed only to CALIBRATE the proxy's bias -- a small labelled set per model / length --
    not inside the search; whether a model needs it shows in the same small set (Llama: none).

200. ARBITRARY MEMORY BUDGETS AT SELECTION (user: "in selection stage we will consider arbitrary memory budgets";
    arbitrary_budget.py). The one-seed choice of 199 costs K RULER runs PER budget. Does it transfer to a budget that
    gets NO benchmark run? Leave one budget out; candidates = the v2 curve's K points (position t = 0 / 0.5 / 1 from
    the proxy's preferred split to the curve top) + the BO pick; held-out seed 0, all A100, vs grid:
                     Llama                                         Qwen
      per-budget     +3.71 / +2.17 / -0.13   (own seed-1 runs)     +5.04 / +0.74 / +0.04
      smooth         +1.88 / +1.87 / +0.09                         +5.04 / +0.85 / +0.04
      nearest        +1.80 / +1.13 / -0.29                         +4.82 / -0.06 / +0.04
      fixed-t        -0.21 / +0.29 / -0.85                         +0.82 / +0.65 / +0.04
      pick           +1.12 / -0.54 / -0.38                         -0.63 / -0.86 / -0.39
    (smooth = per position, the gaussian-kernel (log memory) mean seed-1 gain over the pick at the OTHER budgets.)
    For Qwen the choice transfers completely (smooth = per-budget); for Llama it keeps the mid/high gains and half of
    the low-band gain (its low-band choices jump between neighbouring budgets). So an arbitrary budget can be served
    from a few benchmarked anchor budgets with no new runs; a budget in an erratic region still benefits from its own
    K runs. One global position (fixed-t) is not enough -- the right attention share moves with the budget.

199. GROUP-FRONT STAGE 2 WITHOUT HAND-MADE LEVELS (user: split the search by group with half the combined iterations
    each; "3 attention-share levels seem heuristic"). Stage 1: attention-W and MLP-W fronts (search.py
    --pass_linear_prefix; Llama 75 / Qwen 45 iterations each = half the combined W search), re-scored with the stage-2
    objective (Llama 192 / 133, Qwen 156 / 122 front members). Stage 2 per budget: KV and W memory from the W x KV BO
    pick (195: that split is right); inside W memory the CURVE of (attention-front member + best fitting MLP-front
    member); the proxy completes every split, RULER seed 1 chooses among K = 3 points evenly spaced in attention bits
    from the proxy's preferred split (curve minimum) to the attention front's maximum (gf2_curve.py / gf2_kpts.py).
      composition quality (proxy at the pick's split): Qwen +0.8..+12% / Llama -0.6..+12.8% vs the BO pick
      (192's 600-eval fronts: +9..+37%) -- and on RULER the composition at the pick's own split BEATS the pick
      (Qwen s1 low +5.08* mid +1.02*; the pick's proxy value is a minimum over 10^4 evaluations, optimistic).
    Held-out seed 0, per-budget seed-1 argmax within each candidate set, vs grid (vs pick):
      Qwen  hand {pick, a+0.5, a+1, a=4}        +6.88* / +0.37 / -0.09   (+7.32* / +1.14* / +0.49)
            curve {pick, proxy-min, at-pick}    +3.80* / -0.06 / -0.22   (+4.24* / +0.71  / +0.36)
            curveK {pick, proxy-min, k1, k2}    +6.13* / +0.52 / -0.03   (+6.57* / +1.29* / +0.55*)
      The proxy's own preferred split recovers half of the gain; the K points toward more attention recover all of it:
      curveK = hand within noise, with NO hand rule (the fronts define the candidates; one knob K).
      Llama (every seed-0 arm re-measured on A100; selection on Ada seed 1):
            hand                                +2.01 [+0.40,+3.81] / +1.53 [+0.54,+2.53] / -0.13 [-0.61,+0.33]
            curveK                              +3.56 [+1.86,+5.26] / +2.47 [+1.57,+3.34] / -0.46 [-0.93,-0.02]
            curveK vs pick                      +2.44* / +3.01* / -0.08
      curveK beats the hand levels in Llama's low (+1.5) and mid (+0.9) bands; its high band is slightly below the grid
      because the v1 curve ends at 3.74 attention bits: it Pareto-filtered each group across its COST axis, i.e. let
      the proxy compare different attention budgets (a cross-split comparison), and smargin is non-monotone at the top
      (Llama attention 3.99 b loss 0.303 vs 3.81 b 0.266) -> 4-bit attention dropped. v2 (gf2_curve_v2.py) never
      compares the proxy across a group's cost: per attention-bit bin the lowest loss, MLP at the exact remainder ->
      the curve reaches 3.99 b.
      Llama, ALL-A100 (selection seed 1 and held-out seed 0 both re-measured on A100), vs grid (vs pick):
            hand                  +2.01 [+0.40,+3.81] / +1.55 [+0.57,+2.51] / -0.13 [-0.61,+0.33]   (+0.90* / +2.09* / +0.25)
            curveK (v1)           +3.56 [+1.86,+5.26] / +2.47 [+1.57,+3.34] / -0.59 [-1.11,-0.11]   (+2.44* / +3.01* / -0.22)
            curveK v2             +3.71 [+2.05,+5.42] / +2.17 [+1.19,+3.09] / -0.13 [-0.59,+0.37]   (+2.60* / +2.71* / +0.25)
      v2 closes the high band (= hand) and keeps the low / mid gains over the hand levels (+1.7 / +0.6).
      Qwen, ALL-A100 (both seeds re-measured), vs grid:
            hand                  +6.52 [+4.97,+7.99] / +0.53 [-0.35,+1.47] / -0.15 [-0.84,+0.50]
            curveK v2             +5.04 [+3.56,+6.56] / +0.74 [-0.23,+1.63] / +0.14 [-0.53,+0.80]   (vs pick +5.67* / +1.60* / +0.63)
            hand + v2 (union)     +5.24* / +1.04 [+0.20,+1.86]* / +0.07
      paired v2 vs hand: Llama +1.70 [-0.03,+3.38] / +0.62 [-0.20,+1.44] / 0.00;  Qwen -1.49 [-2.78,-0.18]* / +0.21 / +0.29.
      The front-built candidates are as good as the rule-built shifts overall (better for Llama low/mid, 1.5 lower in
      Qwen's low band), without any hand rule. Figure: visualize/fig/recent_10_stage2_final.png.
    Consolidated as tests/groupfront_stage2.py (curve -> proxy pass via rescore_archive --axis joint -> kpoints ->
    benchmark seed s -> select); Mistral-7B-Instruct-v0.3 is the third model to run through it.
    -> STAGE 2 (final form): KV + W memory from the W x KV BO; inside W memory the group-front curve built without
    any cross-cost proxy comparison (v2); K = 3 points from the proxy's preferred split to the curve's top; per-budget
    argmax on one RULER seed. No hand rule, no tie margin; one knob (K = benchmark runs per budget).

198. HELMET@16K (utils/helmet.py: real tasks at the budget's own context length; Recall json_kv, RAG x4, Re-rank, ICL x4;
    HELMET score = mean of category means; Llama on Ada, budgets where the method left the pick):
      Llama        grid   pick   chosen        (category means: Recall / RAG / Re-rank / ICL)
        4.527     56.13  57.87  55.49
        4.706     64.28  61.97  61.07           grid's Re-rank 30.3 vs 21.8 / 22.5
        4.886     64.68  65.52  65.60
        5.065     67.54  68.45  67.95
        5.245     69.51  69.49  68.56
        5.424     70.25  69.72  69.54
      chosen vs grid: low -0.65 [-3.74,+2.09]  mid -0.63 [-1.59,+0.15]  high -0.83 [-1.60,-0.01]*
      chosen vs pick: low -2.38 [-5.01,+0.21]  mid -0.44 [-1.45,+0.49]  high -0.56 [-1.19,+0.14]
    On HELMET the RULER-chosen attention share brings no gain for Llama (small, mostly n.s. losses; Re-rank and ICL
    move most) although it helped RULER (16K and 32K) and LongBench. The three-way disagreement is the general fact:
    "benchmark-optimal" is target-specific; RULER (key retrieval) is the one that rewards attention precision most.
    Qwen (A100; first run failed on the slow Qwen tokenizer -> adapter loads the fast one, as HELMET does):
        4.025 32.56 / 32.17 / 43.16   4.207 42.19 / 44.43 / 54.56   4.389 50.31 / 55.01 / 57.17   4.570 60.10 / 59.74 / 62.63
        4.752 63.45 / 63.26 / 66.18   4.933 65.52 / 67.71 / 67.66   5.115 67.48 / 68.43 / 68.38   5.297 66.62 / 69.24 / 68.30
        5.478 68.17 / 67.53 / 68.79      (grid / pick / chosen; Recall 41 -> 55 and 46 -> 82 at the two lowest budgets)
      chosen vs grid: low +9.94 [+8.16,+11.48]*  mid +2.47 [+1.37,+3.67]*  high +1.07 [+0.34,+1.86]*
      chosen vs pick: low +7.76 [+5.96,+9.42]*   mid +1.92 [+0.92,+2.97]*  high +0.09
    For Qwen HELMET confirms the RULER choice in EVERY band (incl. the low band where LongBench preferred the grid,
    196): at the budget's own 16K context, attention precision pays on real recall / re-rank / ICL / RAG tasks. Llama
    shows no HELMET gain (small n.s. losses). Transfer summary of the RULER-chosen attention share vs the grid:
      RULER@16K s0  Qwen +6.9*/+0.4/-0.0   Llama +2.0*/+1.4*/-0.1    RULER@32K (vs pick) Qwen +6.8*/+1.1/-0.6  Llama +3.5*/+2.9*/+0.9
      LongBench     Qwen -0.8*/+0.8*/+0.3  Llama +0.0/+1.1*/+0.8*   HELMET@16K          Qwen +9.9*/+2.5*/+1.1* Llama -0.7/-0.6/-0.8*

197. THE ATTENTION SHARE CHOSEN AT 16K HOLDS AT 32K (r32k_eval.py; RULER@32K seed 0, A100). Chosen config vs the BO pick
    at every budget where the method left the pick; the two differ only in the W split (same KV, same W memory), so
    they are iso-memory at any context length.
      Llama  4.527 69.8->73.3  4.706 76.4->80.9  4.886 83.3->84.8  5.065 84.4->87.1  5.245 87.1->87.4  5.424 88.1->89.6
             low +3.51 [+1.00,+6.07]*   mid +2.89 [+1.82,+3.94]*   high +0.92 [-0.20,+2.01]
      Qwen   4.025 52.8->60.0  4.207 65.8->71.8  4.389 71.6->78.8  4.570 79.8->80.5  4.752 82.9->84.3  4.933 85.9->86.9
             5.115 87.1->86.3  5.297 87.5->86.8  5.478 88.1->88.0
             low +6.81 [+5.37,+8.36]*   mid +1.05 [-0.03,+2.12]    high -0.55 [-1.24,+0.14]
    At double the context the gains are as large or larger (Llama mid +1.94 at 16K -> +2.89 at 32K; Qwen low +7.3 ->
    +6.8); nothing significantly worse. The attention-precision effect is a long-context retrieval effect, so it
    grows with the context the KV cache has to serve.

196. THE STAGE-2 METHOD ON LONGBENCH (lb_final.py; 8 datasets / 2,200 examples, seed-free; every budget where the method
    left the pick, three arms per budget: coarse grid pick / BO pick / chosen config; one GPU type per model).
      Llama (Ada), 6 budgets:      grid       pick       chosen
        4.527 [a+0.5]              48.97      49.02      49.00
        4.706 [a=4]                49.13      49.37      49.59
        4.886 [a+0.5]              52.03      51.86      53.61
        5.065 [a+1]                52.07      52.25      53.17
        5.245 [a=4]                52.34      52.64      53.31
        5.424 [a+1]                52.60      53.06      53.18
      chosen vs grid:  low +0.04 (1 budget)   mid +1.05 [+0.57,+1.50]*   high +0.77 [+0.25,+1.28]*
      chosen vs pick:  low -0.02              mid +0.97 [+0.49,+1.49]*   high +0.39 [-0.14,+0.92]
      pick vs grid:    low +0.06              mid +0.08                  high +0.38 [+0.01,+0.72]*
    For Llama the attention share chosen on RULER transfers to LongBench: better than the grid in mid and high, never
    worse.
      Qwen (A100, all three arms re-measured there), 9 budgets:
        4.025 [a+0.5] 39.06 / 37.88 / 38.67   4.207 [a+1] 42.17 / 40.95 / 41.36   4.389 [a+1] 42.18 / 40.74 / 41.13
        4.570 [a=4]   44.35 / 44.20 / 44.98   4.752 [a+1] 47.80 / 47.98 / 49.86   4.933 [a+1] 50.67 / 49.66 / 50.38
        5.115 [a+1]   52.24 / 51.86 / 52.42   5.297 [a+0.5] 52.01 / 52.43 / 52.11 5.478 [a+0.5] 51.68 / 51.00 / 52.15
      chosen vs pick:  low +0.53 [-0.12,+1.24]   mid +1.12 [+0.61,+1.60]*   high +0.47 [+0.16,+0.81]*
      chosen vs grid:  low -0.75 [-1.46,-0.07]*  mid +0.80 [+0.26,+1.35]*   high +0.25 [-0.13,+0.61]
      pick vs grid:    low -1.27 [-1.81,-0.70]*  mid -0.32                  high -0.22
    The attention shift helps LongBench over the pick in every Qwen band (+0.5 / +1.1* / +0.5*), but in Qwen's LOW band
    the grid is better on LongBench than both: the stage-2 BO moved low-band memory from MLP-W into KV (4.207: grid MLP
    2.37 b, K/V 3.07/2.36 b; pick MLP 2.30, K/V 3.50/2.93; chosen MLP 2.17), which is what RULER@16K rewards (+6.9 over
    the grid) and what LongBench -- mostly shorter inputs, little KV pressure, MLP near its 2-bit cliff -- does not. The
    benchmark-optimal allocation depends on the TARGET (its context length): selection on RULER@16K transfers where the
    targets agree (Llama everywhere, Qwen mid/high) and not at Qwen's lowest budgets. The method itself is target-
    agnostic -- choosing among the same candidates with LongBench as the target is the matching test.

195. THE OTHER CROSS-GROUP SPLITS ARE PRICED RIGHT: K/V AND W/KV MOVES DO NOT HELP (kv_share_mk.py / kv_share_eval.py).
    On top of the attention-share choice of 190 (the base), one quantum along each remaining cross-group split: K/V
    (v->k, k->v: one tensor -1 bit in alternate layers, the other +1 bit, memory <= base) and W/KV (kv->w: K and V -1 bit
    in alternate layers -> lowest-bit W slots; w->kv: the reverse, paid by the highest-bit W slots). RULER@16K seed 1,
    paired vs the base over the budgets where the move exists:
                 v->k                  k->v                   kv->w                  w->kv
      Llama   -0.13 [-0.35,+0.08] 2/5   -0.92 [-1.31,-0.54]* 2/9   -1.53 [-1.96,-1.13]* 1/9   -1.00 [-1.58,-0.40]* 1/10
      Qwen    -0.17 [-0.43,+0.07] 5/10  -1.16 [-1.54,-0.79]* 3/10  -1.27 [-1.73,-0.82]* 3/10  -1.45 [-2.18,-0.71]* 1/5
    Every move is neutral (v->k) or a significant loss: the stage-2 BO's K/V balance and its W/KV split are where RULER
    wants them -- the pricing error is specific to attention-W vs MLP-W (188-190), not a general cross-group problem
    (finding 183's within-pool K/V pricing does not survive as a move on the optimised pick). Seed-1 per-budget argmax
    still picks a move at 4 (Llama) / 6 (Qwen) budgets, mostly by < 1 point. Held-out seed 0 of that choice vs the base:
      Llama  low +1.13 [+0.09,+2.11]*  mid -0.09  high +0.09      Qwen  low +0.07  mid -0.39 [-0.84,+0.04]  high -0.19
    The one real gain is Llama's lowest budget, 4.168 w->kv (K/V 2 -> 2.5 bits): 33.9 -> 37.7 on seed 1, 35.5 -> 38.9 on
    seed 0 -- at the most extreme compression the W/KV balance is off too. The other 9 chosen moves were noise picks
    (seed-1 lead of 0.1-1.0 that does not hold: Qwen 4.933 k->v 91.3 -> 89.4, 5.478 k->v 92.2 -> 90.2).
    -> Adding these 4 candidates doubles the benchmark cost per budget for a net ~0 (one real gain, several small noise
    losses). Default move set stays the attention share; the W/KV move is the candidate to add if the lowest budgets
    matter most.

194. INSIDE A LEVEL, WHICH LINEARS MOVE DOES NOT MATTER (within_level_mk.py / within_level_eval.py / within_best_eval.py).
    Per budget and attention level (a+0.5 / a+1 / a=4): the split pilot's hand-made shift + 32 random shifts of the pick at
    the same level (random attention layers for a+0.5, random MLP slots paying), all measured on the stage-2 objective
    (A100, 1,489 configs); the proxy-best one (when not the hand shift) -> RULER@16K seed 1 vs the hand shift:
      proxy gain over the hand shift: median -5.5% (Llama) / -4.0% (Qwen) objective
      RULER, proxy-best vs hand at the same level:  Llama +0.01 [-0.37,+0.37] (wins 9/25)   Qwen -0.13 [-0.49,+0.26] (14/18)
      corr(proxy log-ratio, RULER difference) -0.13 / -0.05;  per-pair RULER difference sd 1.95 / 1.24 (~ seed noise)
    A 4-6% objective gain inside a level carries no RULER signal; the within-level sign agreement of 192 came from 9-37%
    gaps (group-front vs pick). So once the stage-2 search has produced the joint allocation, the hand rule for WHICH
    linears move is as good as a proxy-guided choice -- the only stage-2 decision that moves the benchmark is the LEVEL
    (attention share), and that one the proxy cannot make (192) but one seed of RULER can (193).
    -> stage 2 = the 50x200 BO pick + a fixed attention-share move set (a+0.5 / a+1 / a=4, rule-built) + per-budget
    argmax on one RULER seed. No extra proxy evaluations needed.
    Held-out seed 0 (Qwen; same per-budget levels as 190 were chosen, only WHICH linears move differs):
      proxy-best-within-level vs the hand shift: low -3.25 [-4.41,-2.00]*  mid -0.08  high +0.20
      all of the low-band loss is the lowest budget: 4.025 a+0.5 67.5 vs 75.2 (seed 1: 70.1 vs 74.9) -- at the most
      aggressive budget the proxy-best random shift is a large, reproducible RULER loss (the hand rule lowers gate/up
      before down_proj; the random shifts do not). vs grid: +3.63* / +0.29 / +0.16; vs pick: +4.07* / +1.06* / +0.57*.
    Llama seed 0: proxy-best-within-level vs the hand shift -0.38 / -0.50 / +0.17 (n.s.); vs grid +1.64 / +0.88 / +0.06
      (the hand-shift version: +2.02* / +1.38* / -0.11).
    -> keep the rule-built shift; a proxy-guided choice of which linears move is at best neutral and can hurt.

193. BENCHMARK SELECTION AMONG A FEW STRUCTURED CANDIDATES HAS ~ZERO REGRET (select_regret.py; the user's second core
    problem). Candidates per budget = the pick + its 4 attention-share shifts (split pilot), every one with RULER@16K
    seed 1 AND seed 0 (Llama 45, Qwen 39). Each rule picks from seed 1 only; its picks are scored on held-out seed 0
    (unbiased: seed-0 noise is independent of the choice). Mean seed-0 RULER of the picks, low / mid / high / all:
                 Llama                          Qwen
      acc        60.0 / 87.9 / 92.2 | 81.2      81.6 / 89.1 / 90.8 | 87.5     argmax seed-1 accuracy per budget
      soft       60.0 / 88.4 / 92.2 | 81.4      81.6 / 89.1 / 90.8 | 87.5     logit-based label (160), same runs
      signed     60.0 / 88.4 / 92.2 | 81.4      80.3*/ 88.8 / 90.8 | 87.1
      smooth     54.9*/ 87.8 / 92.2 | 79.7      81.6 / 89.1 / 90.7 | 87.5     pooled with neighbouring budgets
      band       59.3 / 87.4 / 92.2 | 80.9      80.6*/ 89.1 / 90.8 | 87.2     one level per band
      pick       59.3 / 86.0*/ 92.0 | 80.4      74.3*/ 88.0*/ 90.4 | 84.9     no benchmark selection
      oracle     60.0 / 88.4 / 92.4 | 81.5      81.7 / 89.1 / 90.9 | 87.6     seed-0 argmax (optimistic upper bound)
      (* paired CI vs acc excludes 0)
    The plain per-budget argmax on ONE seed is within 0.3 points of the (optimistic) oracle in every band of both
    models; pooling across budgets or bands only adds bias (the best level changes from budget to budget), and logit
    labels add nothing here. Contrast with 161/174: picking among thousands of proxy near-ties had a large winner's
    curse. So the noise / regret problem is solved by WHAT is selected, not by a better estimator: the proxy narrows
    each budget to a handful of STRUCTURALLY different candidates (attention-share levels, each the proxy-best within
    its level), and the benchmark picks among them -- ~5 RULER runs per budget on one seed, held-out regret <= 0.3.
    The remaining gap is candidate quality (what the level-wise candidates can reach), not selection noise.

192. ISOLATED ATTENTION-W / MLP-W GROUP FRONTS DO NOT COMPOSE (groupfront_combine.py, groupfront_eval.py; Llama, RULER s1).
    Stage-1 group fronts (tests/dp_stage1.py --axis w_attn / w_mlp: only that group searched, the other group and KV at
    4 bits; ~600 measured each). Stage 2 per budget: the pick's KV and weight memory, the attention share at the split
    pilot's levels, the best attention-front member for the attention share + the best MLP-front member for the rest.
      RULER@16K s1, group-front / hand-made shift at the SAME attention share (level 0: hand = the pick itself):
        4.168  15.8 / 33.9    4.347  49.1 / 69.0    4.527  61.3 / 76.5    4.706  74.7 / 81.8    4.886  80.7 / 86.5
        best level per budget: group-front loses to the hand-made shift by 0-15 points except 5.065 (+0.5)
      the gov proxy agrees (it is not a proxy-vs-benchmark issue): at level 0 the combo's proxy loss is 9-37% WORSE than
      the pick's (4.527: 1.211 vs 0.884; 4.886: 0.751 vs 0.605; 5.424: 0.471 vs 0.418).
    A product of per-group fronts measured in isolation is far worse than the joint W allocation of the stage-2 pick,
    even by the objective that built both. Qwen (s1) the same, milder: group-front below the hand-made shift at the same
    level in most cells (4.207 a+1 80.3 vs 83.5; 4.570 a+1 86.3 vs 87.9).
    CAUSE (gf_compose_mk.py, proxy only, all A100; swap one group at a time):
                         front context (KV 4, other group 4)         real context (the pick's KV)
                         pick MLP + attn4 | front MLP + attn4         pick W | pick attn + front MLP | front attn + pick MLP
      Llama 4.347        0.909 | 0.985                                1.066 | 1.212 | 1.179
      Llama 4.527        0.777 | 0.866                                0.868 | 1.022 | 0.958
      Qwen  4.207        0.839 | 0.922                                0.892 | 1.023 | 0.972
      Qwen  4.752        0.437 | 0.517                                0.479 |   -   | 0.530
    -> FRONT QUALITY, not (only) non-separability: even in the context the group front was built in, its best member at
    the pick's MLP cost is 8-18% worse than the pick's own MLP allocation. 600 additive-DP evaluations per group cannot
    match the within-group allocation that the joint stage-1 W search (2,727 measured) + stage-2 BO (50x200) found.
    The swap hurts more in the real context (+11-15%), so some interaction adds to it.
    STRUCTURAL FACT for stage 2 (both models, all s1 configs with proxy + RULER): the proxy orders configs WITHIN an
    attention-share level (group-front vs hand-made at the same level: sign agreement Llama 0.89 / Qwen 0.79, n=45/39)
    but barely ACROSS levels at the same budget (0.64 / 0.65, n=81/63).
    -> stage 2 = keep the joint search's allocation (the pick), use the proxy to choose WHICH linears move within a
    level, the benchmark to choose the LEVEL. Test: within_level_mk.py (32 random shifts per budget x level, proxy on
    A100, jobs 1070376-391) -> proxy-best per level vs the hand-made shift on RULER s1.

191. THE ATTENTION-SHARE EFFECT ON LONGBENCH (attn_shift_longbench.py; LongBench 8 datasets / 2,200 examples, paired):
      Qwen   4.207 attn+1 +0.42 [-0.85,+1.64]   4.389 -0.06 [-1.10,+0.92]   4.570 +0.46 [-0.52,+1.48]   (RULER: +8.0 / +3.9 / +0.8)
      Llama  4.347 attn+1 -2.52 [-3.62,-1.31]*   (RULER -14)
             4.706 attn+1 +1.22 [+0.36,+2.13]*  attn=4 +0.22         (RULER +1.5 / +1.7)
             4.886 attn+1 +1.44 [+0.63,+2.28]*  attn=4 +1.54 [+0.70,+2.39]*   (RULER +1.5 / +2.0)
    Llama: the split effect transfers to LongBench in both directions (harm at the lowest budget, gains in the mid band).
    Qwen: the large RULER gains are NEUTRAL on LongBench (no loss) -- they come from RULER's hard key-discrimination
    tasks (multikey_3 34 -> 72), which LongBench's QA / summarisation / code tasks barely exercise. So choosing the split
    with RULER never hurt LongBench here, and helped it for Llama; how much the split matters depends on how
    retrieval-heavy the target workload is.

190. HELD-OUT CONFIRMATION: CHOOSING THE ATTENTION SHARE BY BENCHMARK BEATS THE GRID IN EVERY BAND IT CAN (split_pilot_s0.py,
    split_vs_grid.py). Per budget the attention-share level chosen on RULER seed 1 (189; level 0 = keep the pick),
    judged on HELD-OUT seed 0 (no tie margin anywhere):
      vs the method's current pick (50x200 BO measured-best):
        Qwen   low +7.32 [+5.83,+8.85]*   mid +1.14 [+0.21,+2.05]*   high +0.49 [-0.08,+1.10]
        Llama  low +2.03 (1 budget)       mid +1.94 [+0.95,+2.92]*   high +0.27 [-0.54,+0.99]
      vs the COARSE-GRID pick (the success criterion's baseline):
        Qwen   low 74.7 -> 81.6  +6.88 [+5.35,+8.45]*   mid +0.37 (similar)   high -0.04 (similar)
        Llama  low 58.0 -> 60.0  +2.02 [+0.42,+3.75]*   mid +1.38 [+0.33,+2.40]*   high -0.11 (similar)
    Better-or-similar in every band for both models, better in 4 of 6 band x model cells, WITHOUT the tie heuristic --
    the strongest stage-2 result so far (cf. 174: Llama +1.65/+0.15/-0.22, Qwen 0/0/-0.04). Per-budget selection from
    3-5 levels on a separate seed keeps the winner's curse small (seed-1 in-sample gains ~= held-out gains).
    -> stage 2 = (stage-1 product) + an explicit attention-share variable chosen with a few benchmark evaluations per
    budget. Next: make the variable native (attention-W / MLP-W stage-1 fronts instead of hand-made shifts), and check
    the effect on LongBench (jobs 1067490/491).

189. SPLIT PILOT: THE ATTENTION SHARE IS A SMOOTH, MODEL- AND BUDGET-DEPENDENT STAGE-2 VARIABLE (split_pilot_mk.py /
    split_pilot_eval.py). Every budget of both models, the current pick (level 0) and equal-or-lower-memory variants
    along the attention share of the weight bits (a-0.5 = half the layers' attention -1 bit, MLP +; a+0.5 / a+1 / a=4 =
    attention up, MLP down; KV untouched). RULER@16K seed 1 (selection seed), absolute:
      Qwen   budget  4.025 4.207 4.389 | 4.570 4.752 4.933 | 5.115 5.297 5.478
             a-0.5   55.0  61.3  63.2  |  70.9  76.4  81.4 |  86.2  87.3  90.7
             pick    65.3  75.7  83.6  |  86.3  87.9  89.7 |  89.9  91.2  91.4
             best    74.9  83.5  86.1  |  88.1  89.1  91.2 |  90.8  91.3  91.6   (a+0.5 / a+1 / a=4)
      Llama  budget  4.168 4.347 4.527 | 4.706 4.886 5.065 | 5.245 5.424 5.603 5.783
             a-0.5   16.4  42.2  59.3  |  68.3  77.2  83.7 |  84.2  87.7  90.1  92.2
             pick    33.9  69.0  76.5  |  81.8  86.5  88.4 |  89.0  91.0  93.0  93.6
             best    =pick =pick 78.3  |  83.5  89.1  90.8 |  91.8  92.6  =pick =pick
    Moving bits toward MLP (a-0.5) is much worse everywhere (-4 .. -27). Toward attention: Qwen gains at every budget
    below 5.3 GiB (+9.6 at 4.025, +7.8 at 4.207, then +1-2), Llama gains from 4.5 to 5.4 GiB (+1.6 .. +2.8) but LOSES at
    its two lowest budgets (MLP cannot go lower) and at the top. The current picks sit on the MLP-heavy side of the
    optimum almost everywhere -- the proxy's bias (188). Seed-0 validation of the per-budget choices: jobs 1068252/253.

188. MOVING WEIGHT BITS FROM MLP TO ATTENTION AT EQUAL MEMORY: LARGE RULER GAINS THE PROXY CALLS LOSSES (Qwen;
    attn_shift_mk.py / attn_shift_eval.py). From the method's current pick (50x200 BO measured-best) at each budget,
    variants with every attention linear +1 bit (or all at 4 bits) paid for by MLP bits (equal or lower memory, KV
    unchanged; +0.85 attention bits cost only ~0.13 MLP bits). RULER@16K seed 1, absolute, paired vs the pick:
      budget   pick    attn+1 (w_attn/w_mlp)          attn=4                  gov objective of attn+1 vs pick
      4.207    75.7    83.5 (+7.78 [+5.37,+10.25]*)   82.4 (+6.68*)           +10.9% (worse)
      4.389    83.6    86.1 (+2.45 [+0.39,+4.57]*)    85.8 (+2.20*)           +8.6%  (worse)
      4.570    86.3    87.9 (+1.59 [-0.10,+3.36])     88.1 (+1.72)            +14.4% (worse)
      (4.025: no room -- the pick's MLP is already at 2 bits)
    The gov objective rates the attention-heavy split 9-17% WORSE while RULER gains 1.6-7.8 points: the proxy is
    ANTI-aligned on the attention-vs-MLP axis, so no search driven by it can find these configs, and the W-axis stage 1
    never even sampled them (187). This, not selection noise, is the dominant source of Qwen's stage-2 regret.
    Seed-0 confirmation (Qwen, attn+1): 4.207 +8.03 [+5.35,+10.57]*, 4.389 +3.85 [+1.69,+6.28]*, 4.570 +0.78 (n.s.).
    Llama (seed 1): 4.347 attn+1 -13.99 [-17.24,-10.62]* (its MLP would drop to 2.05 bits), 4.527 +0.51 / attn=4 -2.14,
    4.706 +1.53 / +1.65, 4.886 +1.46 / +1.98 [+0.47,+3.57]*; the gov objective rates every variant 13-26% worse.
    -> the best attention-vs-MLP split is MODEL- and BUDGET-dependent (Qwen: shift hard at low budgets; Llama: never at
    the lowest budgets, mildly at mid), and the proxy carries no information on it (it says 'worse' for the good and
    the catastrophic shifts alike). The split must be an explicit stage-2 variable chosen by a (cheap) benchmark signal.
    SPLIT PILOT running (split_pilot_mk.py / split_pilot_eval.py): every budget of both models, 4 attention-share
    levels around the current pick (a-0.5 .. a=4), RULER seed 1 -> per-band level choice -> seed-0 validation.

187. THE LOW-BAND GAIN LIES OUTSIDE THE STAGE-1 FRONT PRODUCT (Qwen; lowband_ceiling.py, lowband_probe_mk.py,
    split_space.py). Gate: every measured low-band config vs the framework's RULER curve at equal memory (seed 1) --
    Llama max +0.9 (no headroom: low band at this stack's ceiling); Qwen two rotated-pool configs +7.0 / +5.7 above the
    interpolated curve. Equal-memory check, RULER seeds 0 and 1 (absolute; framework = its own pick at that budget):
      4.092 GiB  pool 75.2 / 77.0  vs framework 72.2 / 73.0 (4.104 GiB)   paired +3.09 [+0.41,+5.67]* / +3.93 [+1.26,+6.62]*
      4.139 GiB  pool 76.2 / 78.5  vs framework 75.4 / 76.1 (4.159 GiB)   paired +0.86 [-1.67,+3.35]  / +2.43 [-0.08,+4.94]
    The winners spend W on ATTENTION (w_attn 3.45-3.54, w_mlp 2.12-2.23) and less on V (2.04-2.21 bits) vs the
    framework's 2.91 / 2.23 W and 2.8 V. Their W allocations are NOT stage-1 members: the whole W archive (2,727 measured
    allocations, not only the front) never has attention >= MLP + 1 bit; at 2.5-2.75 W bits its attention bits stop at
    2.97. The W-axis search's proxy (W-only gov JSD) never explores attention-heavy splits, so NO stage-2 algorithm over
    the W x KV front product can reach them -- for Qwen the bottleneck of 'exploiting the front product' is the product
    itself: the attention-vs-MLP split (which RULER prices, finding 169) is collapsed inside the W axis.
    Implication (general): stage 1 should expose module-GROUP axes (attention-W, MLP-W, K, V) as separate fronts, so the
    cross-group splits -- the trade-offs the proxy misprices -- become explicit low-dimensional choices for stage 2.

186. THE PRICING-CHOSEN OBJECTIVE FAILS ITS OWN OPTIMISATION CHECK (Qwen; needle_mix_smargin_pp64_s16_k1_sl8192, the
    cheap needle probe chosen in 185; rescore 221 + 50 x 200 BO + RULER seed 1; obj_eval200.py). Its BO beats its own grid
    pick by 3-20% on the probe at 8/9 budgets (larger margins than any objective before), but RULER seed 1:
                                    low     mid     high
      gov 50x200 + eps 6% (174)     75.1    88.2    91.2
      needle grid pick              74.8    88.4    90.6
      needle 50x200 raw             74.3    87.6    91.0      paired vs gov final: -0.83 / -0.58 / -0.15 (n.s.)
      needle + eps* 15%             74.8    88.2    90.6      paired vs gov final: -0.29 / -0.01 / -0.57 [-1.09,-0.04]*
    -> rejected (its final picks are not even 'similar' in the high band). Raw-vs-gov over the five optimised Qwen
    objectives (mean of bands, seed 1): gov16k +0.30, nqa -0.15, needle -0.52, wt2 -0.61, hard recall -0.79 -- the
    best-PRICED one (needle, 185) is among the worst once optimised, so pool pricing alignment does NOT predict
    optimisation robustness (183's +0.80 on n = 4 did not survive n = 5). Mechanism: pricing is a local linear read of
    a pool spanning a few % of proxy; a 10k-eval search moves 8-20% along the proxy and leaves that regime (Goodhart).
    CONCLUSION for the automatic objective search: screening (ranking + pricing) can reject grossly misaligned objectives
    (wt2), but on these two models no tested alternative (gov 16K, nqa, wt2, recall, hard recall, needle mix) beats the
    gov objectives under optimisation; the objectives stay (Llama gov_smargin_pp128_s32_chat, Qwen
    gov_smargin_pp512_s128_chat) and the calibrated tie remains the guard against proxy over-optimisation.

185. LOGIT-BASED RULER LABELS MAKE THE PRICING CRITERION DECISIVE FOR QWEN; A CHEAP PROBE WINS (cheap_variants.py with
    RULER_LABEL=acc|signed|soft; finding 160's logit labels: same validity as accuracy, far more reliable).
    Pre-specified cheapest variant (no selection): the 5-task needle mix at 8K, FIRST prompt per task (5 prompts, 40,960
    prefill tokens = 61% of the gov objective's), held-out-half alignment vs the current objective (30 splits):
                         label acc               label signed            label soft
      Qwen  smargin     +0.67 vs +0.63 (63%)    +0.79 vs +0.42 (83%)    +0.74 vs +0.57 (73%)
            margin_drop +0.68 vs +0.61 (73%)    +0.80 vs +0.42 (93%)    +0.73 vs +0.57 (83%)
            jsd         +0.55 vs +0.62 (60%)    +0.85 vs +0.43 (93%)    +0.63 vs +0.57 (70%)
      Llama smargin     +0.27 vs +0.64 (13%)    +0.30 vs +0.67 (30%)    +0.35 vs +0.69 (10%)
            margin_drop +0.69 vs +0.74 (43%)    +0.75 vs +0.77 (67%)    +0.77 vs +0.78 (47%)
    -> per model (user: the objective may differ per model): Qwen's automatic choice is the cheap needle probe (better
    priced in every statistic x label, most strongly with the reliable logit labels); Llama keeps its gov objective
    (no variant beats it). Search-legal twin added: needle_mix_smargin_pp64_s16_k1_sl8192 (group N_mix8k_k1; utils/
    data.needle_mix_examples reproduces correlation.py's prompts and keeps the first prompt per task). Caveat: the probe
    is RULER-generated (seed 7, RULER's haystacks) -> gains must also be checked on a non-RULER benchmark.
    Next: verify the twin reproduces the offline variant on 6 pool configs per model, then Qwen's 50 x 200
    optimisation check with it (cheap: ~5 prompts x 8K per eval).

184. COST-CAPPED AUTOMATIC OBJECTIVE SEARCH HITS A DATA LIMIT (cheap_variants.py; user: recall pp512/s16/16K is too
    heavy -- 27 s/eval vs 10-16 s for the current objective -- and the objective may differ per model). The needle-mix
    probe's stored per-prompt token stats let 786 cheap variants per model (context 8K/16K x task subset x prompts per
    task x statistic, capped at the current objective's 65,536 prefill tokens) be scored OFFLINE for pricing alignment.
      in-sample best: +0.97 (Llama: 16K multikey_3+multivalue+multiquery, 1 prompt each, CE; Qwen: 8K single_3,
      2 prompts, margin drop) vs current +0.63 / +0.60 -- but SPLIT-HALF (choose on half the pool, score on the other):
      chosen variant +0.57 +- 0.40 (Llama) / +0.45 +- 0.41 (Qwen) vs current +0.65 / +0.57, better in only 40% of
      splits; the winner changes almost every split. Pre-specified variants (no selection) are no steadier: the
      natural cheapest one (8K, all 5 tasks, 1 prompt each) is +0.68 vs +0.60 (Llama, CE) but +0.12 vs +0.67 (Qwen, CE);
      margin drop +0.59/+0.68 vs +0.60/+0.65. Half-sample alignment sd is 0.2-0.4.
    Verdict: with ~90 RULER-labelled pool configs in 7-10 iso-memory windows, pricing alignment resolves only GROSS
    misalignment (wt2 +0.38); it cannot pick among cheap probes that differ by < ~0.3, and few-prompt probes are noisy.
    183's recall/needle preference (+0.84-0.88 in-sample) is subject to the same caveat. A reliable automatic objective
    search needs a larger labelled pool designed for pricing (allocation varied inside iso-memory windows), i.e. more
    RULER labels per model -- a calibration cost, not a new procedure. The recall-JSD optimisation check was cancelled
    (cost). Current objectives stay.

183. OBJECTIVE PRICING PREDICTS OPTIMISATION ROBUSTNESS (user, 2026-10-03: "isn't it the reason to find better search
    objectives automatically?"; pricing_match.py). Why the raw search loses where it does (why_grid_wins.py): it moves
    memory along directions its objective over-prices -- Qwen high band: KV bits +0.33/+0.64, W bits -0.03/-0.05, QA
    tasks -3.8/-2.2 (5.115 GiB: 91.0 -> 89.3 seed 0, 90.6 -> 89.9 seed 1); Llama 4.706: V/K cut for W, 82.9 -> 80.8 /
    83.0 -> 81.8. So the screening criterion that matters is not in-box ranking but PRICING: standardized within-window
    coefficients of the signal on (attention-W, MLP-W, K, V bits, K/V channels kept), rotated pools, RULER seed 1.
      RULER pricing  Llama  w_attn +0.45 w_mlp -0.10 k_bits -0.42 v_bits -0.11 k_keep +0.34 v_keep +0.21
                     Qwen   w_attn +0.64 w_mlp -0.22 k_bits +0.56 v_bits -0.55 k_keep +0.55 v_keep -0.19
      cosine(proxy pricing, RULER pricing), Qwen (all windows): recall_gov_jsd +0.88, recall smargin +0.87, needle_mix
      +0.84, gov_margin pp512 +0.69, CURRENT gov_smargin pp512 +0.60, gov16k +0.55, nqa +0.48, wt2 margin +0.38.
      Against the four objectives already optimised (raw picks vs gov final, mean over bands): Spearman +0.80 (n=4).
      Llama (all/low/mid/high): gov_margin_pp128_s32 +0.76/+0.70/+0.95/+0.80, CURRENT gov_smargin_pp128_s32
      +0.67/+0.72/+0.94/+0.85; needle_mix_nll +0.89 overall but -0.73 in the high band.
    Best nonnegative pairs reach +0.90 (Llama: needle_mix_nll + gov_margin) / +0.91 (Qwen: recall_gov_jsd + needle_mix).
    Caveats: Qwen's pool has only 7 iso-memory windows (mid/high bands unestimable); n = 4 validation points; the
    recall NLL objective (168) failed although the recall family prices well here (JSD != NLL: JSD penalises V bits).
    TEST (the criterion's own optimisation check): Qwen with its best-aligned search-legal objective
    recall_jsd_pp512_s16_sl16384 (twin of recall_gov_jsd), rescore 221 + 50 x 200 BO + RULER seed 1 of its raw picks
    (jobs 1061775-79). Llama is not re-run: its best-aligned candidate differs from the current one only marginally.

182. THE FRAMEWORK'S LLAMA GAIN HOLDS ON A SECOND HELD-OUT SEED (seed 2 for its 4 switched Llama picks + 1 Qwen):
      Llama  50x200 all-ctx + eps 4%  seed 0: +1.65* / +0.15 / -0.22*   seed 2: +2.35 [+1.42,+3.20]* / +0.82 [+0.34,+1.29]* / +0.01
      Qwen   50x200 all-ctx + eps 6%  seed 0:  0 / 0 / -0.04            seed 2:  0 / 0 / +0.13
    Better-or-similar on both held-out seeds for both models; Llama low band better on both, mid better on seed 2.

181. STAGE-2 DECISION, RESULT (stage2_decide.py, rule of 180; every arm calibrated per arm on seed 1, judged on held-out
    seed 0 and seed 2; paired vs the coarse-grid pick, * = CI excludes 0):
                                 extra   eps* sw    seed 0: low / mid / high          seed 2: low / mid / high
      Llama fine+coarse grid      +777    2%  4/10   +0.41 / +0.07 / 0               +1.32* / +1.24* / 0
            BO 4/16/64K (800)     +800    2%  6/10   +0.31 / +0.64* / -0.15          +0.99 / +0.72* / +0.14
            BO 16K (800)          +800    6%  0/10   = grid                           = grid
            BO all-ctx (50x200)   +10011  4%  4/10   +1.65* / +0.15 / -0.22* (sim.)   n/a (its 4 switched picks lack seed 2)
      Qwen  fine+coarse grid      +816   10%  0/10   = grid                           = grid
            BO 4/16/64K (800)     +800    2%  2/10   +0.03 / 0 / -0.04                +1.01* / 0 / +0.13
            BO 16K (800)          +800    6%  1/10   0 / 0 / -0.04                    0 / 0 / +0.13
            BO all-ctx (50x200)   +10000  6%  1/10   0 / 0 / -0.04                    n/a
    Every arm is better-or-similar everywhere (the calibrated tie makes each one safe). For Qwen no arm is 'better' on
    seed 0. For Llama two costlier arms are better where the grid is not: BO 4/16/64K in the MID band on BOTH held-out
    seeds, BO all-ctx 50x200 in the LOW band on seed 0. BO 16K-only gains nothing under per-arm calibration (its seed-1
    worst band is negative at every eps < 6%) -> the 180 contingency (run BO 16K at 50 x 200) is NOT triggered.
    DECISION: stage 2 = MULTI-CONTEXT product BO + calibrated tie (the current framework); the grid alone never wins
    a band. Open: whether the 50x200 all-ctx LOW-band gain holds on a second held-out seed (its mid gain is smaller than
    the 800-eval multi-context arm's) -> RULER seed 2 for its 5 switched picks (Llama idx 1/4/5/8, Qwen idx 7;
    jobs 1061520/521). Note: per-arm worst-band calibration is stricter than 163's pooled calibration (BO 16K Llama got
    +1.09*/+0.65* there): one eps per arm forfeits a band's gain whenever another band is slightly negative on seed 1.

180. PRE-REGISTERED STAGE-2 DECISION (2026-10-03, before the numbers are read; stage2_decide.py queued). Arms with
    seed-0 and seed-1 RULER for their per-budget picks: coarse grid (+0 evals), fine+coarse grid, BO 4/16/64K (800),
    BO 16K (800), BO all-ctx (50 x 200). Every arm gets the same automatic rule (tie margin vs the coarse-grid pick,
    eps from the seed-1 worst band); verdict on held-out seed 0 (+ seed 2 where measured), per band, per model:
      better = paired CI > 0 vs the coarse grid; similar = CI lower bound > -0.5.
      DECISION: among arms that are better-or-similar in EVERY band for BOTH models, keep the cheapest; a costlier arm
      is kept only if it is 'better' in some band for some model where the cheaper one is not.
      If BO 16K (800) wins that way, run BO 16K at the user's 50 x 200 (the one missing arm) and decide 16K vs all-ctx
      on seed 0 by the same rule. Seed 0 has been looked at often, so the final claim uses fresh seeds (>= 3) later.

179. HARD-RECALL OBJECTIVE AT 50 x 200 (Qwen; recall_hard_nll_pp512_s16_sl16384, 3 decoys per span; seed 1, both
    pipelines calibrated + scored on seed 1). Its BO beats its grid pick on the probe at 9/9 budgets (-2 .. -12%), but
    RULER (absolute)              low     mid     high
      gov 50x200 + eps 6% (174)   75.1    88.2    91.2
      hard grid pick              74.8    88.3    91.1
      hard 50x200 raw             74.2    87.7    90.3      paired vs gov final: -0.97  -0.52  -0.88 [-1.59,-0.15]*
      hard + eps* 15%             74.8    88.3    91.1      paired vs gov final: -0.29  +0.12  -0.11 (n.s.)
    Verdict: rejected -- optimising the decoy recall probe lowers RULER in every band (the 800-eval easy-recall result,
    finding 168, repeats at 10k evals with decoys); the tie rule again falls back to its grid picks.
    SUMMARY 175-179 (Qwen search-objective optimisation check, 50 x 200 each): of four screening-tied candidates, three
    lose when optimised (wt2, hard recall clearly; nqa mildly) and one (gov16k) does not; under the automatic tie rule
    all four reduce to the current gov objective's picks. -> Qwen keeps gov_smargin_pp512_s128_chat; the objective
    screening + optimisation check is what the automatic procedure must contain (screening alone would have switched).

178. gov16k OBJECTIVE AT 50 x 200 (Qwen; gov_smargin_pp512_s128_chat_sl16384 = the current objective at 16K, screening
    regret 0.59; seed 1, both pipelines calibrated + scored on seed 1). The FIRST candidate whose own search picks do not
    lose: RULER (absolute)        low     mid     high
      gov 50x200 + eps 6% (174)   75.1    88.2    91.2
      gov16k 50x200 raw           75.3    89.0    91.1      paired vs gov final: +0.19 [-1.15,+1.50]  +0.79 [-0.02,+1.61]  -0.07
      gov16k + eps* 15%           75.1    88.3    91.2      (worst band at eps 0 = -0.15 vs its OWN grid pick -> never switch)
    (for contrast, raw vs gov final: wt2 -0.94/-0.62/-0.26, nqa -0.31/+0.17/-0.31.) The automatic rule returns the grid
    picks, so as a pipeline gov16k == gov. The mid-band hint is borderline on the calibration seed -> held-out check,
    RULER seed 0 of its 9 raw picks vs the gov final picks (s0_rawcheck.py):
      gov16k raw vs gov final, seed 0:  low -0.28 [-1.57,+1.04]  mid -0.46 [-1.26,+0.37]  high -0.74 [-1.41,-0.10]*
    The seed-1 mid gain was calibration-seed luck (it reverses held out) -> gov16k rejected like the others, and the
    single worst-band tie margin stays (a per-band margin would have nothing to keep). Cost: 2x the 8K proxy per eval.

177. nqa OBJECTIVE AT 50 x 200 (Qwen; nqa_smargin_pp512_s128_chat = narrativeqa 8K, screening regret 0.65 -- tied;
    obj_chain.sh -> obj_eval200.py, RULER seed 1, both pipelines calibrated + scored on seed 1). Its BO beats its grid
    pick on the nqa proxy at 9/9 budgets (-0.5 .. -16.8%); RULER (absolute, 9 budgets):
                                    low     mid     high
      gov 50x200 + eps 6% (174)     75.1    88.2    91.2
      nqa 50x200 raw                74.8    88.4    90.9      <- milder than wt2 (175): long-document proxy
      nqa 50x200 + eps* 10%         75.1    88.3    91.2      (switches only where its margin > 10%: 5.297)
      paired, nqa final vs gov final: low -0.07 [-0.77,+0.65]  mid +0.12 [-0.15,+0.40]  high 0.00
    Verdict: similar to the gov objective, not better -> no reason to switch (gov stays; nqa is no cheaper).

176. GP vs RBF AS THE STAGE-2 BO SURROGATE (user question; cpu_jobs/actquant_twin/gp_vs_rbf.py, offline on the three
    finished 50 x 200 archives; train on everything measured up to round R, test on the 1000 products the BO measured
    in rounds R+1..R+20, i.e. where the acquisition actually steers). In-box Kendall tau (ranking inside +-0.5% memory
    boxes, what steering toward the best per budget needs), GP (Matern-5/2 ARD, n<=3000) vs RBF (cubic + linear tail,
    the predictor/rbf.py math, all training points):
                       R=20          R=60          R=120         R=180
      Qwen wt2         0.33 / 0.26   0.37 / 0.35   0.40 / 0.29   0.49 / 0.44
      Qwen gov         0.73 / 0.74   0.69 / 0.69   0.68 / 0.67   0.60 / 0.61
      Llama gov        0.73 / 0.71   0.76 / 0.74   0.72 / 0.71   0.70 / 0.67
    GP equal or better in 10/12 (RBF ahead by <= 0.013 in the other 2), lower RMSE in 11/12, and its 95% intervals cover
    0.87-0.98 -- the EHVI/LCB acquisition needs that sd, which an RBF interpolant does not have. Cost: GP predict over
    the 456,705-pair universe 67 s vs RBF 12 s per round (fit ~5 s warm-started; the 75-min stall was an uncapped
    L-BFGS, now --gp_maxiter 100). Verdict: keep the GP in stage 2; switching would trade a small but consistent
    ranking loss + the acquisition's uncertainty for ~55 s/round. Not the bottleneck either way: the final pick uses
    MEASURED values, and the near-tie ranking that limits selection (Qwen wt2 tau 0.3-0.5) is hard for both.

175. wt2 OBJECTIVE AT THE FULL 50 x 200 BUDGET (Qwen; mk_objpicks.py + obj_eval200.py; 2026-10-02). Same automatic
    pipeline as the gov objective (174): wt2's own grid pick (221 grid configs rescored under wt2) vs its own 10k-eval
    BO pick, eps calibrated on RULER seed 1 by the worst band. Its BO beats its grid pick on the wt2 proxy at 8/9
    budgets (-2 .. -11%), but RULER seed 1 (absolute, 9 budgets):
                                    low     mid     high
      coarse grid (gov)             75.1    88.2    91.2
      gov 50x200 + eps 6% (174)     75.1    88.2    91.2
      wt2 50x200 raw                74.2    87.6    90.9      <- optimising wt2 lowers RULER in every band
      wt2 50x200 + eps* 15%         75.0    88.3    91.2      (calibration picks the largest margin = no switch)
      paired, wt2 final vs gov final: low -0.18 [-0.83,+0.50]  mid +0.15 [-0.46,+0.77]  high 0.00
    Verdict: wt2 is NOT better than the gov objective (similar only because the tie rule falls back to the grid
    picks); 173's 800-eval failure is confirmed at 10k evals and the calibrated tie rule is what keeps it harmless.
    Both pipelines are calibrated AND scored on seed 1 here (equally optimistic), so no seed-0 run was spent.

174. DECISIVE TEST: 50 x 200 STAGE 2 + AUTOMATICALLY CALIBRATED TIE MARGIN (calib_bo200.py; product BO over all
    contexts, ~10k evals; eps chosen on RULER seed 1 by the worst band, same rule for both models; held-out seed 0):
                   eps*   switches   low                     mid                     high          (vs coarse-grid pick)
      Llama        4%     4/10       +1.65 [+0.76, +2.58]*   +0.15 [-0.36, +0.67]    -0.22 [-0.40, -0.06]*
            raw    0%    10/10       +1.34 [-0.28, +2.84]    -0.56 [-1.28, +0.16]    -0.25 [-0.63, +0.14]
      Qwen         6%     1/10        0.00                    0.00                   -0.04 [-0.29, +0.23]
            raw    0%    10/10       -0.44 [-1.71, +0.81]    -0.77 [-1.48, -0.04]*   -0.41 [-0.95, +0.14]
    The bigger search gets a bigger calibrated margin automatically (Llama 2% at 800 evals -> 4% at 10k; Qwen 6%),
    which removes the 10k-search regressions (Llama mid -0.56 -> +0.15, Qwen mid -0.77* -> 0.00) and keeps Llama's
    low-band gain (+1.65*, same as at 800 evals: +1.71*). Both models meet the success criterion on the held-out seed
    (Llama high -0.22 has lower bound -0.40 > -0.5 = similar). The search budget adds no RULER value beyond 800, but with
    calibrated selection it no longer hurts -- the framework runs at the user's 50 x 200 safely and automatically.

173. THE CHEAPEST 'TIED' OBJECTIVE FAILS THE OPTIMISATION CHECK (Qwen; finding 171's stage 2; obj_eval.py).
    wt2_margin_pp512_s128_chat (screening: statistically tied with the current gov objective, 5x cheaper) drove its own
    stage 2 (221 grid configs rescored, product BO 16K 800 evals); measured-best picks, RULER seed 1 (calibration):
      vs gov-objective BO picks   low -1.90 [-3.21, -0.69]*   mid -0.02 [-0.87, +0.84]   high +0.17 [-0.31, +0.64]
      vs coarse grid              low -1.04 [-2.32, +0.24]    mid -0.19                  high -0.10
    Ranking a fixed pool equally well (stage 1) does not mean surviving optimisation: the search exploits what a
    2K-token wikitext proxy cannot see (long-context degradation) exactly where it matters (low band). With recall (168)
    this is the second candidate that screening passed and the optimisation check rejected -> the objective-selection
    procedure needs both stages; 'cheapest tied' is not safe without stage 2. (50 x 200 resume running for completeness.)

171. AUTOMATIC SEARCH-OBJECTIVE SELECTION (user, 2026-10-01: the automatic process is for the SEARCH OBJECTIVE).
    Stage 1 = screening: bench_calib --recommend (cross-validated front + band RULER regret, statistically tied set,
    cheapest tied wins) re-run on the ROTATED W/KV-split pools (rotation is the default stack; recall probes judged by
    their search-side twins via bench_calib.SEARCH_TWIN):
      Llama (94 configs, 11 chat candidates): RECOMMENDED gov_smargin_pp128_s32_chat (= current; tied with
            gov_jsd_pp128_s32_chat); bagged regret 0.43 vs label-noise floor ~0.45-0.56.
      Qwen  (96 configs, 16 chat candidates): 13 statistically TIED; bagged best gov_smargin_pp512_s128_chat (= current)
            0.57; the cheapest tied, wt2_margin_pp512_s128_chat (1.4 s vs 6.7 s per arch), is RECOMMENDED.
            recall_gov_jsd tied (front 1.04, band 0.79).
    Stage 1 cannot see Goodhart: recall ranked the pool well (166) yet LOST when the search optimised it (168: the
    search spent memory on V, which the probe over-rewards). So stage 2 = OPTIMISATION ROBUSTNESS: each shortlisted
    objective drives a real stage 2 (rescore the 221 grid configs + product BO 800 evals), and its per-budget picks get
    RULER on the CALIBRATION seed only; the objective whose optimised picks do best in the worst band wins.
    Running for Qwen's recommended wt2_margin (5x cheaper): rescore + BO -> picks -> RULER seed 1, vs the gov-objective
    picks (seed 1 already measured).

170. AUTOMATIC PER-MODEL SELECTION RULE (utils/bench_calib.py --calibrate_selection; near-tie set = contenders,
    calibration = RULER seed 1 only, scored on held-out seeds 0/2). Per band: tau of the primary among its top-5; a
    candidate tie-breaker is adopted if tau < 0.3 and its seed-1 gain > 0.5 pt; RULER verification only if a
    split-half estimate inside seed 1 gains > 0.5 pt. Candidates: recall NLL / JSD / smargin.
                     tau(cal)  decision                     held-out gain vs the primary pick (95% CI)
      Qwen  low      +0.00     recall NLL tie-breaker       +1.63 [+0.85, +2.43]*   (verification would be +1.81*)
            mid      -0.27     none (no candidate > 0.5)    (verify would be +0.00)
            high     +0.10     verify (split-half +0.54)    +0.11 [-0.30, +0.57]  -- marginal
      Llama low      +0.20     none (recall NLL forced: -1.19 [-2.22, -0.13]*; verify split-half +0.32)
            mid      +0.53     none (proxy trusted)
            high     +0.10     none (verify split-half +0.01; held-out +0.06)
    The automatic rule reproduces the hand-derived conclusions (gov for both; recall only as Qwen's low-band
    tie-breaker; nothing for Llama) without using the test seeds, and rejects every move that would have hurt.

169. WHY THE BEST PROXY DIFFERS BY MODEL (user, 2026-10-01; rotated pools only -- rotation is the default stack;
    why_models.py). Within iso-memory windows (Llama 93 configs / 12 windows, Qwen 95 / 7; RULER seed 1):
    (A) what varies inside a budget (sd): Qwen w_attn .21 / w_mlp .23 / v_bits .75 / k_keep .12 vs Llama .14/.13/.53/.09
        -- Qwen's KV costs 0.44x Llama's per token (4 KV heads x 28 layers vs 8 x 32), so a budget holds far more varied
        W/KV splits.
    (B) what each signal prices (standardized within-window coefficients; + = more of it is better):
                          w_attn  w_mlp  k_bits  v_bits  k_keep  v_keep   R2
        Qwen  RULER       +0.62   -0.20  +0.55   -0.55   +0.60   -0.23   0.44
              gov         +0.12   +0.39  +0.50   -0.57   +0.52   +0.40   0.79
              recall      +0.48   -0.03  +1.01   -0.82   +0.52   +0.02   0.78
        Llama RULER       +0.45   -0.10  -0.42   -0.11   +0.34   +0.21   0.18
              gov         +0.46   +0.37  -0.07   -0.00   +0.74   +0.13   0.26
              recall      +0.42   +0.01  +0.08   -0.17   +0.57   +0.52   0.58
        Qwen: gov barely prices attention-W bits (+0.12 vs RULER +0.62) and over-prices MLP bits and V channels; recall
        reproduces RULER's profile (attention-W, K precision, no V-keep credit). Llama: gov already prices attention-W
        like RULER (+0.46 vs +0.45); recall over-prices V/K channel keeping (+0.52/+0.57) that RULER barely rewards.
    (C) which RULER tasks carry the in-window differences (sd, pts) and correlate with each proxy:
        Qwen  concentrated in hard retrieval/aggregation: niah_multikey_3 13.4, cwe 11.7, multikey_2 7.6, single_3 7.1,
              vt 6.1 (easy single_1/2 saturated: 0.4/1.4). recall > gov on every NIAH task (+0.45..+0.78 vs +0.32..+0.65);
              RULER avg corr: recall +0.78, gov +0.68 (the two proxies correlate +0.88 overall; they differ at near-ties).
        Llama spread over ALL task families (sd 5-13 each, incl. QA/vt/cwe/fwe); gov tracks every family (+0.45..+0.66),
              recall is weak on vt (+0.10), multikey_2 (+0.11), QA (+0.28/0.30), cwe/fwe (+0.30/0.33);
              RULER avg corr: gov +0.71, recall +0.46.
    => Qwen's near-tie differences are RETRIEVAL failures driven by attention-W bits and K precision (a pattern a
    long-range copy probe sees and a gov-continuation proxy does not); Llama's are BROAD degradation across task types,
    which a broad fidelity proxy tracks and a retrieval-only probe misses. Plausible contributors (not tested): Qwen's
    GQA 7:1 (each KV head serves 7 query heads) and its K outlier channels make K / attention-projection error matter more
    for retrieval. Caveats: Llama's RULER is poorly explained by these 6 features (R2 0.18); Qwen has only 7 windows.

168. RECALL AS THE STAGE-2 OBJECTIVE: NO-GO (Qwen; grid 221 rescored with recall_nll seed 0 in 25 min, product BO 16K
    800 evals on it, picks per budget (i) best seed-0 value, (ii) best of that top-5 on FRESH recall seed 7; RULER seed 0,
    recallbo_eval.py):
      seed-0 pick - coarse grid   low -0.77 [-1.58, +0.05]   mid 0.00 (same picks)   high -0.53 [-1.11, +0.03]
      seed-7 pick - coarse grid   low -0.77 [-1.61, +0.05]   mid -0.43 [-0.92, +0.11]   high -0.25 [-0.71, +0.19]
      (all 9 budgets; vs the gov stage 2 the seed-0 pick is low -0.77 [-1.58, -0.01]*)
    (same vs the gov stage 2). The recall search's best configs are mostly the grid's own (identical RULER in 5 of 8
    boxes) and where it differs it loses (4.207: 74.1 vs 76.4). Recall alone ignores what the gov objective captures;
    it helps only LEXICOGRAPHICALLY -- gov first (search + top-5 shortlist), recall to break the near-ties (166).
    Final Qwen recipe: gov stage 2 + tie rule; recall tie-breaker among the top-5 in the bands the calibration flags.

167. RECALL AS A SELECTOR OVER A WIDE SET (Qwen; 'search with gov, select with recall' among the gov top-20 per budget
    from the union of all A100 archives, 11.8k configs; top20_eval.py). RULER seed 0 of the recall-NLL pick:
      vs coarse-grid pick        low +0.83 [-0.47, +2.32]   mid -0.51 [-1.16, +0.15]   high -0.77 [-1.38, -0.19]*
      vs BO 16K + tie (6%)       low +0.83 [-0.52, +2.17]   mid -0.51 [-1.19, +0.15]   high -0.71 [-1.21, -0.19]*
    Among 20 candidates recall's own noise wins at the ceiling (high band, where configs differ by < 0.5 pt) -- the same
    winner's curse as the gov proxy's. Recall helps only as a TIE-BREAKER among a few near-ties in the low/mid band
    (166: top-5, low +1.22*, mid +0.41*). -> use it per band (the calibrated switch), never as a wide re-ranker.
    Running: recall NLL as the stage-2 OBJECTIVE (rescored grid 221 done in 25 min; BO 16K 800 evals).

166. LONG-RANGE RECALL PROBE FIXES QWEN'S NEAR-TIE RANKING WITHOUT A BENCHMARK (162's probe, parameters fixed a priori:
    gov_report test docs to 16K, 8 spans at 5-75% depth, 12-token cue -> score the next 20 tokens; proxy_bed.py,
    recall_pick.py). Qwen, test bed:
                                        contenders (3-seed RULER)            rotated pool (RULER s1)
                                        tau low / mid / high  low regret     tau low / mid / high  low regret
      current smargin pp512            -0.20 / -0.40 / -0.27   2.30         +0.37 / +0.70 / +0.97   1.50
      recall NLL (answer-referenced)   +0.24 / +0.40 / +0.13   0.54         +0.60 / +0.64 / +0.92   0.64
      recall JSD                       +0.07 / +0.36 / +0.27   0.54         +0.62 / +0.68 / +0.87   1.03
      recall smargin                   -0.36 / +0.18 / +0.07   2.45         +0.45 / +0.63 / +0.84   0.42
    As a TIE-BREAKER among the proxy's top-5 per budget (paired RULER vs the proxy's pick, seeds 0/1/2 pooled):
      recall NLL   low +1.22 [+0.45, +1.99]*   mid +0.41 [+0.04, +0.78]*   high +0.05 [-0.23, +0.33]
      recall JSD   low +1.22 [+0.48, +1.93]*   mid +0.38 [-0.02, +0.77]    high +0.25 [-0.08, +0.60]
    = the same gain as top-5 RULER verification (163: low +1.20*, mid +0.45*) at ~5 x 30 s per budget and with no
    benchmark in the loop. The directional (answer-referenced) NLL is the most consistent, as 'Displacement Is Not
    Direction' (arXiv 2606.19558) predicts for near-baseline configs.
    LLAMA (no-harm check): recall is WORSE than Llama's gov objective -- contenders low regret 1.70 vs 0.39, rotated
    pool low tau +0.29 vs +0.86 and regret 9.13 vs 2.64; a z-sum of the two does not beat gov either. So recall is a
    Qwen fix, not a universal objective: the objective must be chosen PER MODEL (the calibration stage's proxy choice
    by in-window CV does exactly this).
    GRIDBOX (third set: all grid configs in each box, spread-out rather than near-ties; RULER seed 0; recall_gridbox.py):
      Qwen  gov tau +0.68/+0.72/+0.58 (regret 0.00/0.38/0.20); recall NLL +0.66/+0.82/+0.38 (0.17/0.29/0.23), paired vs
            the gov pick -0.17 / +0.09 / -0.03 (all n.s.); recall JSD +0.87/+0.78/+0.64 -> neutral where configs differ a
            lot (both proxies work there); recall's value is at the NEAR-TIE level (contenders) and in the rotated pool.
      Llama recall NLL vs gov pick: low -2.79 [-3.78, -1.83]*, mid -0.73* -> confirms: not for Llama.
    Top-20 'search with gov, select with recall' test (Qwen, 180 configs) pending.

165. EXTERNAL BASELINE 1 -- UNIFORM PRECISION (mk_uniform.py / vs_uniform.py; RULER@16K seed 0, paired, per band).
    One AWQ bit-width for all linears x one KIVI (bits, group) for all K/V x one ThinK pruning, same accounting (16K,
    residual 128, sink 8, rotation), best objective among uniform configs with memory <= budget (93 / 105 candidates).
                                   low                        mid                        high
      Llama coarse grid - uniform  +57.7 [+55.9, +59.7]*      +28.7 [+27.4, +29.9]*      +2.46 [+1.73, +3.22]*
            BO 16K+tie - uniform   +59.8 [+57.9, +61.6]*      +29.6 [+28.4, +30.7]*      +2.43 [+1.71, +3.18]*
      Qwen  coarse grid - uniform  +56.6 [+54.7, +58.5]*      +25.1 [+23.8, +26.5]*      +2.91 [+2.01, +3.88]*
            BO 16K+tie - uniform   +56.6 [+54.7, +58.6]*      +25.1 [+23.8, +26.5]*      +2.85 [+1.95, +3.77]*   (9/10 budgets)
    Below ~4.7 GiB (Llama) / ~4.75 GiB (Qwen) every uniform config must use W2 AWQ, which collapses RULER to 0.2-18%;
    mixed precision holds 37-87%. At high budgets the gain is +2.4-2.9 pts. This -- not stage-2 refinements of +-1 pt --
    is the headline effect of the method; the stage-2 comparisons are ablations on top of it.

164. CHEAPER VERIFICATION WITH ANCHOR PROMPTS (tinyBenchmarks idea, Polo et al. ICML 2024; verify_subset.py). Anchors
    chosen on the rotated W/KV-split pool (other configs, same seed-1 prompts); the contenders' top-5 verified on the
    subset of seed 1 only; gain vs the proxy pick on held-out seeds 0/2:
                               low                     mid                     high
      Qwen  full 650 prompts   +1.20 [+0.52, +1.88]*   +0.45 [-0.04, +0.91]    +0.11
            discrim 25% (156)  +1.35 [+0.45, +2.17]*   +0.44 [-0.01, +0.89]    +0.11
            random 25%         -0.13                   +0.45                   +0.11
            discrim 50% (325)  +1.43 [+0.66, +2.21]*   +0.45 [+0.01, +0.93]*   +0.19
      Llama full               +0.27                   +0.25                   -0.03
            discrim 25%        -0.42 [-0.95, +0.05]    +0.25                   -0.03
            discrim 50%        +0.28                   +0.22                   -0.03
    Prompts whose correctness varies most across OTHER configs carry the ranking: at 50% verification costs half with no
    loss on either model; at 25% it holds for Qwen only. -> verification = top-5 x the discriminative half of one
    validation seed (2.5 full-run equivalents per budget instead of 5).

163. CALIBRATED SELECTION RULE, retrospective (cpu_jobs/actquant_twin/calib_rule.py): every knob fitted on RULER seed 1
    only, judged on held-out seeds 0 and 2, per band.
      tie threshold eps (grid 0-6%, maximise the worst band's seed-1 gain over the arms' picks):
        Llama eps* = 2% (= the hand-set value)  held-out low +1.09 [+0.58, +1.59]*  mid +0.65 [+0.42, +0.86]*  high -0.01
        Qwen  eps* = 6% (keeps the grid pick)   held-out low  0.00                  mid  0.00                  high +0.02
              (hand-set 2% scored low +0.41* here, but 2% was chosen on seed 0, which is in this test set)
      verification switch (verify the top-5 on seed 1 where near-tie tau(proxy, seed-1 RULER) < 0.3):
        Llama tau low +0.33 / mid +0.13 / high +0.20 -> verify mid, high: held-out mid +0.25 [-0.25, +0.74], high -0.03
        Qwen  tau low +0.20 / mid -0.13 / high +0.09 -> verify all:     low +1.20 [+0.51, +1.88]*, mid +0.45 [+0.01, +0.92]*,
                                                                         high +0.11 [-0.31, +0.53]   (vs the proxy's own pick)
    The seed-1 calibration recovers the hand-set rule for Llama and, for Qwen, says "do not trust stage-2 proxy margins,
    verify instead" -- both meet the success criterion on held-out seeds without using them to decide.

161. MORE STAGE-2 SEARCH DOES NOT HELP RULER (ablation; seed 0 only, per the few-seeds rule; vs the coarse-grid pick):
                                    low                     mid                     high
      Llama BO 16K (800 eval)    +2.09 [+0.70, +3.40]*   +0.77 [+0.25, +1.30]*   +0.05 [-0.22, +0.31]
            BO all-ctx 200 rnds  +1.34 [-0.21, +3.02]    -0.56 [-1.34, +0.22]    -0.25 [-0.65, +0.13]   (10.2k evals)
             + tie 2%            +1.13 [-0.30, +2.63]    -0.56 [-1.31, +0.18]    -0.41 [-0.85, +0.00]
            split sweep (+480)   +1.50 [+0.18, +2.80]*   +0.26 [-0.43, +0.98]    -0.24 [-0.62, +0.14]
      Qwen  split sweep (+432)   -1.62 [-2.91, -0.32]*   -0.62 [-1.39, +0.15]    -0.74 [-1.30, -0.19]*
            BO all-ctx 200 rnds  -0.44 [-1.77, +0.86]    -0.77 [-1.50, -0.09]*   -0.41 [-0.97, +0.17]   (10.2k evals)
             + tie 2%            -1.07 [-2.14, +0.01]    -0.21 [-0.72, +0.32]    -0.47 [-0.90, -0.08]*
    On the proxy the 200-round BO beats the fine grid by 0.65-2.3% in every cell, yet on RULER it is worse than the
    800-eval BO in mid/high: with ~10x the candidates per box the measured-best pick's proxy margin grows like the max of
    noise (sd * sqrt(2 ln n)), so it exceeds a fixed 2% tie threshold and the tie rule no longer protects. Qwen's sweep
    (more near-ties along exactly the mispriced split) loses everywhere. => stop at ~800 evaluations; the frozen stage 2
    = product BO (800 evals) + 2% tie rule. (A multiplicity-scaled threshold would be needed for bigger searches.)

160. LOGITS INSTEAD OF ACCURACY (user, 2026-09-30: "why only accuracy, not the generated tokens or logits?";
    ruler_soft.py). Every RULER sample stores the greedy generation's top-5 log-probs; tokenizer-free per-sample scores
    from the first 8 generated tokens (where RULER answers sit): conf = mean chosen log-prob, signed = +-(1-e^-margin)
    by correctness, soft = score * exp(conf). Contenders, seeds 0/1/2, per band:
      reliability of in-box differences across seeds   acc: Llama .86/.77/.54, Qwen .83/.49/.04
                                                        soft: Llama .93/.92/.77, Qwen .87/.75/.94   (conf/signed up to .98)
      VALIDITY = metric on seed a predicts ACCURACY on seed b:  acc .86/.77/.54 | .83/.49/.04;
                                                               soft .87/.78/.34 | .84/.51/.22
      tau(proxy, 3-seed metric): Llama signed low +0.73 / high +0.45 (acc +0.47 / +0.05); Qwen ~0 for every metric.
    The logits measure config differences far more reliably (at the ceiling accuracy sees none), but those are
    confidence differences that mostly do not become accuracy differences on other samples: as a predictor of
    held-out accuracy soft ~ acc (better only in Qwen high). Selection by soft on validation seeds = selection by
    accuracy (verification below). Qwen's weak proxy is not label noise: its tau is ~0 against the reliable metrics too.
    Uses: noise-free diagnosis (which configs are 'near-flip'), and Llama's proxy is validated by the margins.
    TOP-K VERIFICATION, Qwen now complete (LOSO, accuracy-selected; soft-selected in brackets):
      top-5  low +1.66 [+0.92, +2.37]* (+1.76*)   mid +0.52 [+0.06, +0.98]* (+0.52*)   high +0.21 [-0.18, +0.60] (+0.16)
      top-3  low +0.39 [-0.25, +0.99]             mid +0.57 [+0.12, +1.02]*            high +0.26 [-0.12, +0.64]
    -> Qwen agrees with Llama in mid (+0.5-0.7*), and gains strongly in the low band where its proxy is weak; Llama low
    stays neutral (top-5 +0.05 [-0.57, +0.61]). Costs 5 RULER runs per budget (one validation seed works about as well
    as two: Qwen top-5 single-seed pairs low +1.76*, mid +0.52*).

159. ONE-SHOT RIDGE DESIGN (twin, pfp_twin_strat.py; user: "better 2nd search than BO"): per (context 1K-1M, memory
    level) slot the lowest-LCB unmeasured pairs, round-robin, 1 x 800 or 2 x 400 fully parallel batches -- would cut
    wall-clock ~10x vs 16-200 sequential BO rounds. Twin y_true regret at +800, 16K low/mid/high | worst cell over 6
    contexts x 3 bands:   Llama: fine grid 2.13/2.03/1.36 | 3.81;  BO all-ctx strat 2.49/1.98/1.40 | 4.47;
    ridge 1x800 2.72/2.15/1.96 | 4.49;  ridge 2x400 2.81/1.88/2.05 | 4.65.   Qwen: grid 1.43/1.36/1.32 | 1.86;  BO 2.24/
    1.32/0.81 | 2.24;  ridge 1x800 2.58/1.43/0.95 | 2.58;  2x400 2.48/1.42/0.75 | 2.50. NO-GO: worse than the BO at equal
    evaluations, and it starves the lowest memory stratum (3-5 of 800 evaluations below the 16K p30).

155. DENSE W/KV SPLIT SWEEP (elite_search --sampler sweep; 2026-09-30): per budget box (16K, +-0.5%) the eps-band
    products cut into 48 equal-count wbits bins, the lowest-GP-mean unmeasured pair of each bin measured, seeded with
    the fine+coarse A100 grid: Llama +480, Qwen +432 evaluations, one parallel batch each (~1 h on 4 A100), 0 failures.
    Motivation 154: at low budgets the measured joint value is the signal, so measure the whole split. RULER seed 0
    post_search 20 jobs submitted (arm 'split sweep' in arm_ruler.py); judge with the tie rule (157) too.

158. WHY QWEN LOOKS NOISY: RULER NOISE AT THE CEILING (mid/high) + A WEAK IN-BOX PROXY (low/mid). (user, 2026-09-30.)
    (a) contenders, RULER seeds 0/1/2 (qwen_noise.py):
                  RULER  in-box spread  reliability of in-box      tau(proxy, 3-seed mean)
                  level  (3-seed mean)  differences seed-to-seed
        Llama low  59.4    1.67 pt         +0.86                      +0.47
              mid  86.4    0.65            +0.77                      +0.33
              high 91.9    0.27            +0.54                      +0.05
        Qwen  low  74.2    1.44            +0.83                      +0.13
              mid  88.1    0.48            +0.49                      -0.27
              high 90.6    0.20            +0.04                      +0.00
        Qwen saturates earlier; its mid/high in-box differences are half / entirely RULER noise (Qwen's RULER is also
        more numerics-sensitive: 6-15% of samples change A100 vs Ada, vs 2-3.5% for Llama). In the low band the
        differences are real for both models, but Qwen's proxy barely ranks them (tau +0.13 vs +0.47). Mechanism (122):
        smargin ignores attention-projection W bits (RULER's strongest lever) and over-values keeping V channels; Qwen's
        KV is cheap in memory (0.055 GiB per eff-KV bit at 16K vs 0.126), so each box holds a wide spread of exactly
        those allocations -> many mispriced near-ties -> more candidates = more noise-chasing (156: fine grid worse).
    (b) STRUCTURAL CORRECTION (proxy_correct.py): log L - b1*w_attn - b2*v_keep, b fitted on the rotated pool (RULER
        seed 1), applied unchanged to contenders / gridbox. Qwen: mid +0.47 / +0.24 / +0.36 (seeds 0/1/2, each n.s.),
        gridbox mid +0.33, low -0.12 / +0.08 / +0.41, gridbox low -0.30 -> no low-band gain. Llama: low -2.42* (gridbox
        -3.91*). NO-GO (Qwen mid is a lead, 7 fitting windows only).

157. TIE RULE (one-standard-error / hysteresis toward the grid; cpu_jobs/actquant_twin/tie_rule.py): an arm's pick
    replaces the coarse-grid pick only if its proxy is lower by more than eps; eps = 2% ~ 2 sd of the proxy's own noise
    (GPU numerics 0.5-0.7% + document sampling ~1%). RULER seed 0 vs the grid pick, per band (switches = budgets moved):
                               eps   switches   low                     mid                     high
      Llama BO 16K             0%    9/10    +2.09 [+0.82, +3.35]*   +0.77 [+0.24, +1.29]*   +0.05 [-0.20, +0.32]
                               2%    5/10    +2.07 [+0.77, +3.28]*   +0.84 [+0.34, +1.34]*   -0.04 [-0.17, +0.09]
      Qwen  BO 16K             0%   10/10    -0.13 [-1.35, +1.05]    -0.41 [-0.98, +0.15]    -0.45 [-1.02, +0.09]
                               2%    3/10    +0.21 [-0.44, +0.88]    +0.00                   -0.18 [-0.60, +0.22]
      Qwen  BO 4/16/64K        0%   10/10    -0.21 [-1.41, +0.95]    -0.32 [-0.91, +0.24]    -0.72 [-1.30, -0.12]*
                               2%    2/10    +0.03 [-0.64, +0.65]    +0.00                   -0.04 [-0.30, +0.23]
    It keeps Llama's real gains (large proxy margins) and removes Qwen's losses (sub-2% switches were noise-chasing).
    eps picked from 4 values on seed 0 -> seeds 1/2 (running) are the confirmation. A proxy-only selection rule (no other
    metric), i.e. part of the stage-2 method, not a re-rank.
    CONFIRMATION (12:40; Llama seeds 0/1/2 pooled, Qwen seeds 0/1 (27/31 picks with seed 1)), vs the coarse-grid pick:
                               eps   low                     mid                     high
      Llama fine+coarse grid   0%    +0.93 [+0.36, +1.47]*   +0.60 [+0.19, +1.05]*   -0.09 [-0.31, +0.13]
            BO 4/16/64K        0%    +0.86 [+0.02, +1.70]*   +0.69 [+0.38, +0.98]*   +0.01 [-0.17, +0.19]
            BO 16K             0%    +1.78 [+1.01, +2.55]*   +0.64 [+0.34, +0.93]*   -0.08 [-0.24, +0.07]
                               2%    +1.71 [+0.99, +2.43]*   +0.60 [+0.33, +0.90]*   -0.01 [-0.09, +0.06]
      Qwen  fine+coarse grid   0%    -1.44 [-2.38, -0.54]*   -0.26 [-0.77, +0.26]    -0.46 [-0.78, -0.13]*
                               2%    -0.58 [-1.21, +0.06]    +0.00                   -0.41 [-0.74, -0.08]*
            BO 4/16/64K        0%    +0.37 [-0.43, +1.17]    -0.23 [-0.68, +0.17]    -0.53 [-0.94, -0.11]*
                               2%    +0.18 [-0.31, +0.67]    +0.00                   -0.02 [-0.22, +0.18]
            BO 16K             0%    +0.37 [-0.40, +1.21]    -0.29 [-0.71, +0.14]    -0.39 [-0.76, +0.01]
                               2%    +0.26 [-0.22, +0.74]    +0.00                   -0.12 [-0.43, +0.19]
    Qwen with ALL 3 seeds (13:10): BO 16K + tie 2%: low +0.48 [+0.08, +0.89]*, mid 0.00, high -0.09 [-0.34, +0.15];
    BO 4/16/64K + tie 2%: +0.45 [+0.07, +0.85]*, 0.00, +0.03 [-0.13, +0.18]; without the tie rule high -0.37* / -0.45*.
    => PRODUCT BO + TIE RULE (eps 2%) meets the success criterion on BOTH models: Llama better in low and mid, similar in
    high; Qwen similar in every band (lower bounds > -0.5). Without the tie rule Qwen loses in the high band. Llama's
    seed-0-only "fine grid ~ grid" was noise: pooled over 3 seeds every Llama arm beats the coarse grid in low and mid.

156. RULER OF THE 800-EVAL STAGE-2 ARMS vs THE COARSE GRID (seed 0, Ada, 10 budgets, paired per band; arm_ruler.py):
                                  low                      mid                      high
      Llama fine+coarse grid   +0.41 [-0.58, +1.40]    +0.07 [-0.66, +0.86]    -0.13 [-0.48, +0.23]
            BO 4/16/64K        +0.31 [-1.16, +1.65]    +0.72 [+0.28, +1.20]*   -0.08 [-0.41, +0.24]
            BO 16K             +2.09 [+0.70, +3.40]*   +0.77 [+0.25, +1.30]*   +0.05 [-0.22, +0.31]
      Qwen  fine+coarse grid   -1.35 [-2.60, -0.08]*   -0.73 [-1.47, -0.04]*   -0.57 [-1.04, -0.14]*
            BO 4/16/64K        -0.21 [-1.38, +0.92]    -0.32 [-0.92, +0.28]    -0.72 [-1.33, -0.15]*
            BO 16K             -0.13 [-1.36, +1.03]    -0.41 [-0.95, +0.16]    -0.45 [-1.02, +0.11]
    Llama: more proxy search helps (BO 16K meets the success criterion on seed 0). Qwen: more proxy search HURTS -- the
    fine grid, which only adds candidates, is worse in every band: with ~4x more near-tie candidates per box the
    measured-best pick selects more document noise (winner's curse, 149), and Qwen's proxy ranks near-ties against
    RULER (in-box tau < 0). Seeds 1/2 for all 32 / 31 unique picks running (save/awq_table/2609301030_*_picks_arms).

154. SHRINKAGE SELECTION: NO-GO (user, 2026-09-30: "reduce regrets and noise"; cpu_jobs/actquant_twin/shrink_select.py).
    Pick each box's config by the GP posterior mean (product GP on the stage-1 inputs, 3.1k / 3.2k A100 products) instead
    of the measured docs 0-7 value -- the noisy-BO recommendation rule, meant to undo the winner's curse of 149. Paired
    RULER@16K vs the current pick, per band:          low                     mid                     high
        Llama seed 0 / 1 / 2               -1.50* / -0.98  / -0.15     +0.42 / +1.44* / +0.07     -0.32 / -0.57* / -0.24
        Qwen  seed 0 / 1                   -1.04* / -0.51              +0.69* / +0.24             -0.04 / +0.12*
    and no better on unseen gov docs 24-31. The shrunk pick follows the COMPOSITION's W/KV exchange rate, and at low
    budgets that rate is wrong in the direction RULER cares about: the measured joint value there carries real
    (RULER-aligned) interaction, not only document noise. So the low-band residual is signal -> keep measured-best.

153. TOP-K RULER VERIFICATION (user, 2026-09-29: "we can use top-5 config verification if it works well"). Per budget box
    the proxy's top-k contenders get RULER@16K on seeds 0/1/2 (Ada); pick the best on the OTHER seeds, score on the
    held-out seed vs the proxy's own pick, paired over samples (leave-one-seed-out, each test sample used once;
    cpu_jobs/actquant_twin/pfp_verify.py). Llama, per band (RULER pts, 95% CI):
                     low                     mid                      high
          top-3   -0.27 [-0.67, +0.12]    +0.74 [+0.36, +1.11]*    +0.24 [+0.01, +0.48]*
          top-5   +0.05 [-0.57, +0.61]    +0.74 [+0.35, +1.14]*    +0.21 [-0.04, +0.44]
    the mid gain is mostly 4.886 (+3.33* on one held-out seed); 4.168 loses -2.01 [-5.1, +1.1] on seed 0 (the pick
    that won seeds 1+2 is worse there). It helps where contenders are near-ties (mid/high) and does not help -- may
    hurt -- in the low band, where the contenders differ most and 1 RULER seed is too noisy to choose among them.
    Cost: k x (validation seeds) RULER runs per budget (10-15x one run). Qwen seeds 1/2 pending -> adopt only if Qwen
    agrees, and then for mid/high only (the success criterion needs the low band >= -0.5 pt at the lower bound).

152. IDEAS TO REDUCE REGRET AND NOISE, tested offline (user, 2026-09-29), + "why is MCKP better at Qwen's low budgets?"
    (a) W/KV TILT (score = log L + lam * W-share at fixed memory, lam leave-one-box-out on RULER): Llama contenders tau
        +0.18 -> +0.32 but gridbox unchanged; Qwen WORSE on both sets (-0.10 -> -0.28, +0.66 -> +0.54); lam flips sign
        between sets. NO-GO: RULER's W/KV preference is not a stable, calibratable tilt of the proxy.
    (b) REPRESENTATIVE DOCUMENTS (8 of docs 0-23 whose config x doc factor loadings average to the pool's, zero extra
        cost): regret on unseen docs 24-31 2.15 -> 1.07% (Llama), 1.87 -> 0.63% (Qwen) -- the best 8-doc proxy we have
        -- but RULER regret among contenders 0.47 -> 0.60 / 0.97 -> 1.12 pts. A better gov proxy is not a better
        RULER picker at the contender level: NO-GO for the goal.
    (c) the proxy IS a good coarse selector: over all grid configs in a box, in-box tau(proxy, RULER) +0.56 / +0.66 and
        pick regret 0.25 / 0.19 pts; it fails only among near-ties (the top-5 differ by ~0.7 RULER pts ~ seed noise).
    (d) MCKP at Qwen's low budgets (RULER seed 0, paired vs the grid): 4.03 +3.11 [+0.22, +6.11], 4.21 +0.63 [-1.80,
        +3.17], 4.39 +1.55 [-0.80, +3.82]; at 4.03 / 4.21 it picks FEWER W bits and MORE KV (eff_kv 3.10 vs 2.58, 3.23 vs
        2.58) -- KV is cheap for Qwen (0.055 GiB per eff-KV bit at 16K vs 0.76 per W bit). One budget is marginally
        significant on one seed; Llama MCKP is far worse at the same budgets (-21 / -16 / -7.6, additivity breaks in
        the aggressive corner). Not an algorithm advantage; and (a) shows "more KV" is not a rule that transfers.
    (e) A100-40GB SXM gives the IDENTICAL proxy to A100-80GB (12/12 configs, both models) -> a fallback that keeps a
        comparison on one GPU type (the NSGA arm moved there).

149. WHY NO SEARCH ALGORITHM BEATS THE GRID: THE SEARCH OVERFITS ITS 8 DOCUMENTS. (user, 2026-09-29: "why are you
    just insisting grid anchors? can't we suggest more effective and efficient search methods?") 148's yardstick was
    the same 8 documents every search optimises, so it could only say "saturated". Measured instead:
    (a) the W x KV interaction left after the stage-1 composition (residual 1.4-1.5%) is NOT predictable from layer
        structure: co-location of W and KV compression corr ~0.0, 128 layer-aligned cross terms explain 1% / -3% of
        it, boosted trees on per-layer features 8-15% (mostly additive, not cross) -> no model can steer a search to
        "complementary" pairs the grid misses.
    (b) 96 configs x 32 documents, one document per evaluation, all on Ada (save/awq_table/perdoc): for the top-5
        contenders of each box (by the stored 8-doc proxy) the in-box spread is 1.0% / 0.9% on the objective's docs 0-7
        but 2.2-3.5% / 1.3-1.8% on fresh docs; fresh 8-doc sets agree with each other (corr 0.47-0.69 / 0.50-0.65),
        docs 0-7 barely agree with them (0.04-0.19 / 0.27-0.33). Regret of the pick on UNSEEN docs 24-31:
                                            Llama    Qwen
          pick by docs 0-7 (current)        2.15%    1.87%   (random pick 2.76% / 1.43%: Qwen WORSE than random)
          pick by another 8 docs            1.53-1.75 0.57-0.63
          pick by 16 docs (0-15)            1.51%    0.57%
        i.e. the contenders all look alike on docs 0-7 because every search (NSGA, grid, compose...) selected them on
        those docs -- the classic reuse-of-holdout overfitting (Dwork et al., Science 2015). More search on the same
        8 documents buys proxy, not quality; that is why NSGA-200 / PSI / BO cannot beat the grid on anything real.
    (c) multi-fidelity by fewer documents does not help among contenders (1/2/4-doc vs 8-doc in-box corr 0.24-0.64).
    PROPOSAL (to test): an overfitting-aware product search -- W x KV eps-band pairs screened by the composition
    prior, evaluated on ROTATING document subsets from a larger pool (same cost per evaluation, surrogate with a
    document effect, so it learns doc-general quality), finalists raced on held-out documents one document at a
    time (1/8 of an evaluation each; irace / F-race style elimination). TEST RUNNING: RULER seed 0 for all 95
    contenders on Ada (save/awq_table/2609291900_*_contenders) -- does the fresh-document pick also have the better
    RULER? -- plus 12 of them on A100 (RULER hardware check). Go/no-go on the algorithm follows that result.
    (d) the config x document disagreement is STRUCTURED: per-doc sd 5.5-8.9% among contenders, top SVD component 25-40%
        of it, loadings correlated up to +-0.6 with the W share at fixed memory -- documents differ in how they trade W
        error against KV error, and docs 0-7 sit off-centre on it. Fix by EVALUATION PROTOCOL, not by optimizer
        (measured matrix, regret on unseen docs 24-31): fixed docs 0-7 2.15% / 1.87%; a FRESH fixed 8 for the
        selection 1.54% / 0.57%; all 24 docs (3x cost) 1.65% / 0.62%; rotating 8-of-24 with an additive doc model
        1.88% / 0.86% (reusing the searched docs in any form brings the bias back). => search on docs 0-7, select the
        per-box contenders on 8 fresh docs (~50 extra evaluations per model) = held-out validation; it re-ranks the
        contenders, so it needs the user's decision (no-rerank rule).
    (e) RESULT (RULER seed 0 on Ada for all 95 contenders): inside a box the top-5 differ by only sd 0.77 / 0.66 RULER
        pts (best - mean 1.0 / 0.95) -- about one seed's noise. In-box tau(proxy, RULER): Llama docs 0-7 +0.18..0.22,
        fresh docs +0.32..0.38; Qwen NEGATIVE for every document set (-0.05..-0.23) and every proxy pick is no better
        than random (0.97-1.15 vs 0.92 pts). => held-out-document selection fixes the proxy's overfitting but does NOT
        buy RULER among contenders: NO-GO. At the contender level no stage-2 algorithm can be told apart on RULER;
        stage-2 algorithms differ for the goal only where they pick a different REGION (W/KV split / memory use),
        which is where the earlier significant RULER wins came from.
    (f) RULER itself depends on the GPU type: the same config on A100 vs Ada differs on 2-3.5% (Llama) / 6-15% (Qwen)
        of the samples, config means by -0.43..+0.23 pts -- about half the in-box contender spread. RULER comparisons
        must also be run on one GPU type (earlier campaigns alternated A100 / Ada by index).

148. HOW TO SEARCH THE W x KV eps-FRONT PRODUCT EFFICIENTLY? (user, 2026-09-29.) Enumerate it; it is exhausted.
    Goal: stage 2 = the joint configs post_search picks from; better-or-similar than the grid per band at low cost.
    (a) The proxy is DETERMINISTIC PER GPU TYPE and differs between types: 12 configs re-measured -> L40S twice
        and A100 once each reproduce the two stored values EXACTLY (12/12 per model, both models; RTX6000ADA = L40S
        exactly, so the split is A100 vs Ada); across types
        the same config differs by sd 0.52% (Llama) / 0.70% (Qwen) per measurement (121 / 88 replicated configs).
        The anchor grid (grid_plus_mckp) was measured on Ada (L40S/RTX), fine grid / compose / NSGA stage 2 on
        A100, so every merged archive mixes the two. Proxy differences below ~1% are GPU numerics, not quality:
        e.g. NSGA's Qwen 4.03 pick (a significant RULER win) beat the best grid-measured config in its box by
        0.28% -- inside that band; Llama 4.35 (the other win) by 1.9%.
    (b) Headroom: over ALL 2,524 / 2,186 measured products (grid, fine grid, NSGA, compose, hybrid, elite), the
        best product in the box IS a grid (coarse or fine) point at 15 of 19 budgets; the other gaps are 0.16-1.0%
        except Llama 4.17 (2.5%, same bits, other members -- and NSGA's own 4.17 pick already reaches it).
    (c) Pool simulation (strategies choose among measured products; truth = raw and DENOISED values, the latter a
        GP on all data with the measured noise floor; regret of the RAW argmin pick per memory level, by band):
          strategy (evals)                         Llama low/mid/high   Qwen low/mid/high   (denoised %)
          coarse anchor grid (221)                 3.38 / 2.73 / 1.09   2.66 / 2.10 / 1.38
          fine anchor grid (792 / 825)             1.14 / 0.57 / 1.20   0.34 / 0.39 / 0.67
          lattice-EHVI BO, stage-1 GP (+300 = 521) 1.17 / 1.73 / 0.52   1.45 / 0.95 / 0.87
          lattice-EHVI BO, stage-1 GP (+600 = 821) 1.04 / 1.05 / 0.64   1.12 / 0.43 / 0.84
          adaptive refinement, mean jump (~600)    1.14 / 0.70 / 1.35   0.45 / 0.84 / 0.86
        Plain record-staircase EI (PSI's utility, no lattice) degenerates into filling bit resolution: box regret
        flat over +600 evals. Adding member effects (ids + genomes) to the GP: CV rmse 1.71 -> 1.57% (new members
        2.03 -> 1.97%), BO results unchanged. No acquisition beat the fine grid at equal evaluations.
    (d) Adaptive refinement beyond the fine grid (tests/anchor_grid.py --refine, added): at a 1% jump tolerance 47 /
        51 of the 56 fine gaps still qualify (1,272 / 1,427 pairs) and the largest jumps are all in the W < 2.5,
        KV < 1.7 corner below every budget -- a budget-free utility spends there; the pool simulation hid this
        because it could not go finer than the fine anchors.
    DECISION: the efficient product stage 2 is the fine anchor grid (~800 evaluations, embarrassingly parallel,
    ~1/4 of the NSGA run); measure the whole stage-2 archive on ONE GPU type (re-measure DOE rows otherwise);
    treat in-box differences < ~1% as ties. PSI 1W1KV test cancelled (1032893 / 1032894): its DOE mixes Ada and
    A100 values and (b)/(c) leave it nothing to find. The NSGA 200-iteration resume stays (user-requested).
    Remaining lever is SELECTION among near-ties, not search.

147. IS THE NSGA STAGE 2 DESIGNED TO EXPLOIT THE STAGE-1 eps-FRONT PRODUCT? Only indirectly. (user, 2026-09-29.)
    Design: genome of 336 / 308 per-module genes, ε-band blocks as seeds, block-swap crossover (stays in the
    product), per-gene knowledge mutation (leaves it), RBF on the genome, NSGA-III over (loss, wbits, eff_kv).
    Evidence that the product is where the value is:
      * 17 of its 20 per-budget picks ARE exact products of stage-1 members (both halves in the stage-1 archives);
        its significant RULER wins (Llama 4.35, Qwen 4.03) are products; the off-product picks (Llama 4.17 /
        4.89, Qwen 5.30) are ties;
      * the fine anchor grid -- pure product enumeration, no search, ~1k evals -- matches or beats it on the proxy
        per box (Llama -1.7 vs -1.5%, Qwen -2.5 vs -0.2%) and picks the SAME config at Llama 4.35 / 4.53 / 4.71;
      * a genome surrogate needs ~1,000 joint evals to predict what stage-1 inputs predict from 30 (128).
    So ~90% of its evaluations (off-product mutations) buy little; it reaches good products through the anchors and
    block crossover. A product-level stage 2 = candidates are (W member, KV member) pairs of the ε-bands, exact
    comps, stage-1-informed surrogate with uncertainty, a budget-free coverage/improvement acquisition, 1 W x 1 KV
    per evaluation (AWQ table: no build to amortise).
    TEST: the existing product-pool engine (second_search_new.py) in 1W1KV mode (companion_kv 1), sampler PSI
    (record-staircase improvement over the W/KV plane, budget-free), surrogate sqrty_ard_gp on plstyp + stage-1
    losses, warm-started with the fine anchor grid (998 / 1,037 measured), 20 iterations x 50 cells (jobs 1032893 /
    1032894); then post_search RULER per band vs grid, fine grid, NSGA stage 2.

146. HAS A FULL, WELL-DESIGNED HEAVY STAGE-2 SEARCH BEEN RUN? (user, 2026-09-29.) Not under the current stack.
    Joint evaluations per method (both models): anchor grid 221 (the cheapest; anchors = stage-1 proxy, pick =
    joint proxy); composition 229 / 341; fine anchor grid ~1,000; hybrid 341 + 1,200 (Qwen; early stop at round
    24); NSGA stage 2 with the grid in its DOE: configured it200 x n50 but STOPPED at iteration 60 (~3,500 evals) by
    the 2%-over-20-iterations rule; NSGA3-500 (26k evals) was a different, unseeded design and lost to the grid.
    So "200 iterations x 50 candidates" of the WINNING design was never run to the end. TEST (cheap: ~2 h per 60
    iterations): resume both anchored NSGA runs from iter_60 to 200 without early stop (jobs 1032875 / 1032876),
    then post_search RULER per band vs iter-60 and the grid (3 seeds where picks change). Expectation from the
    evidence (plateaued proxy, 8-document winner's curse, NSGA3-500's loss): no gain or a small loss; if so, the
    early stop is confirmed as the right budget.

145. THE GRID'S BEST CONFIG vs THE GRID'S PICK (user, 2026-09-29: "do we measure all benchmark scores in the anchor
    grid configs?"). No -- every comparison so far is against the grid's PICK (the proxy's choice inside each
    post_search box; seed 0 via post_search, seeds 1-2 where picks differ). RULER on the other grid configs existed
    only for 14 needle-vs-gov configs. The criterion of 144 ("better than or similar to the best grid configs")
    needs the grid's RULER-BEST per box: measuring RULER seed 0 for every grid config inside the 10 boxes (64 Llama
    / 59 Qwen = 123, of which 14 done -> 109 runs, ~55 GPU-h; not all 221 grid configs: the others lie in no box).
    The per-box RULER max on the same seed is an OPTIMISTIC oracle (winner's curse over 3-10 configs); a second seed
    would make it unbiased if our method sits within its noise.

144. SUCCESS CRITERION MET BY THE NSGA STAGE 2 (user, 2026-09-29: "our search is enough if it is better than or
    similar to the best anchor-grid configs"). Per band, all budgets (original 10 + extra low mid-points), identical
    picks = 0, differing picks on RULER seeds 0-2, pooled paired CI of (NSGA stage 2 pick - grid pick):
      Llama  low  +1.72 [+1.07, +2.39] BETTER   mid +0.42 [+0.01, +0.82] BETTER   high 0.00 [0, 0] SIMILAR
      Qwen   low  +0.84 [+0.51, +1.19] BETTER   mid 0.00 [0, 0] SIMILAR           high +0.01 [-0.17, +0.19] SIMILAR
    (LongBench at the differing low budgets: one win, two ties, 136.) Criterion: "better" = CI above 0, "similar" =
    lower bound above -0.5 pt. The remaining question is cost: the fine anchor grid (~1k evals, no search) and the
    hybrid are judged by the same rule; the cheapest method that meets it becomes the default.

143. ROTATED-KV CORRELATION: WHAT EXISTS AND WHAT IS MISSING (user, 2026-09-29). The objective was chosen on the
    UNROTATED 200-arch pools (2607301912 / 2608120441; findings 26-52), then smargin (89). Under the deployed
    stack (AWQ table + KV rotation) the correlation was re-measured on W/KV-SPLIT pools (8 configs per iso-memory
    window -- exactly the in-budget decision the selector makes; RULER seed 1, disjoint from test seed 0):
      Qwen  120 configs, 25 proxies (gov jsd / margin / smargin x 2 protocols, 16K, n32, wt2, needle, nqa, token
            dump) -> 119: no candidate beats the current smargin under CV.
      Llama  94 configs, only gov smargin (2 protocols), needle, nqa -> the Llama objective has NOT been
            re-validated against its natural alternatives under rotation.
    The 200-arch pools were rotated only for 20 (Llama) / 5 (Qwen) configs. Re-measuring them fully (~400 RULER
    runs, ~230 GPU-h) is not worth it: their windows mix unrelated configs and mostly measure the global,
    memory-driven correlation (finding 1), while the W/KV-split pools measure the selection problem itself.
    GO (cheap, labels exist): Llama rotated pool + gov jsd/margin pp128_s32 & pp512_s128, margin pp128_s128, wt2
    jsd/margin, and the 32-doc token dump (offline aggregations), 94 jobs.

142. FILTERING NOISY RULER SUBTASKS: NOT FOR REPORTING, AND IT DOES NOT MAKE DECISIONS BETTER. (user, 2026-09-29.)
    Variants: full 13 tasks; drop the 2 QA tasks (SNR ~0 on both models, 141c); drop QA + niah_single_1/2.
    (1) Within pool windows the filtered score agrees with the full one at tau 0.78-0.85 and names a different best
        config in 2-3 of 12 windows -- it is a different target, not a denoised one.
    (2) 17 measured pairs, decide on seed 1, judge by the FULL score on seeds 0 (+2): full 14/17 correct (0.08 pts
        lost), drop-QA 12/17 (0.11), drop-4 13/17 (0.09). Removing QA removes its share of the real differences too.
    (3) The main result (139) is robust to it: Llama differing low-band budgets mean +2.26 (full) / +2.52 / +2.08;
        Qwen +3.07 / +3.07 / +3.68.
    (4) Re-allocating the same 650 items across tasks by Neyman allocation (n_t ~ paired-difference sd; QA sd 32-38
        pts vs 17-31 elsewhere) cuts the SE of a paired RULER difference only 1.01 -> 0.98 pts (6% fewer items).
    Verdict: report full RULER; for internal decisions a filtered subset only buys 15-31% cost at slightly lower
    accuracy. RULER's per-seed paired SE (~1 pt) is essentially irreducible at fixed cost -- the levers are FEWER
    candidates (the top-3 shortlist, 141d) and MORE samples only where a decision is close (sequential racing).

141. WHY WE ARE STUCK IN REGRET AND NOISE, AND A BENCHMARK-EFFICIENT WAY OUT (user question, 2026-09-29).
    (a) The effect is the size of the noise. Configs the proxy nearly ties differ by 0-2 RULER pts; the paired
        difference of two configs on one RULER seed (650 items) has SE 0.3-1.1 pts (17 pairs measured, seeds
        0-2), so 1-2 pt effects need ~2,000 paired items (3 seeds). Mid / high bands have < 1 pt headroom (the
        best config in a window is 0.2-1.0 pt above the proxy's pick), i.e. below one seed's noise.
    (b) The selector is only moderately aligned: in-box tau 0.40 (Qwen) / 0.69 (Llama); it underprices W bits
        (122 diagnosis); six alternative objectives failed (121-122, 134, 137); searching the proxy harder only
        adds winner's curse (130, 133, 135).
    (c) Part of RULER carries no selection signal. Per-task within-window spread vs sampling noise (50 items):
        qa_squad / qa_hotpot SNR ~0 on both models (sampling sd 6-7 pts > between-config sd), niah_single_1/2
        ~0.5-0.9 on Qwen (saturated); cwe, multiquery, multivalue, single_3, multikey_1 carry most signal
        (SNR 8-29). Dropping the 4 low-SNR tasks gives the SAME paired |t| (median 1.17 vs 1.14 over 17 pairs)
        at 9/13 of the cost -- a 31% cheaper selection benchmark, not a less noisy one.
    (d) The proxy is a good SHORTLISTER even though it is a poor PICKER. Within the pool windows (8 configs),
        the regret of the best config inside the proxy's top-k (perfect benchmark on the shortlist):
                   top-1   top-2   top-3   top-4
          Qwen     0.77    0.48    0.36    0.27     (low band 1.28 -> 0.56 at top-3)
          Llama    1.29    0.72    0.04    0.04     (low band 2.64 -> 0.00 at top-3)
        So benchmarking only ~3 candidates per budget recovers 55-97% of the regret.
    Related work: Signal and Noise (Heineman et al., NeurIPS 2025: SNR predicts decision accuracy; filter noisy
    subtasks); tinyBenchmarks / IRT anchor points (Maia Polo et al., ICML 2024) and adaptive item selection
    (Fluid benchmarking 2025; BayesAME 2026); racing / best-arm identification (F-Race; LUCB, Kalyanakrishnan
    2012; successive halving) and multi-fidelity BO (Kandasamy 2016) for picking among few noisy candidates;
    prediction-powered inference (Angelopoulos et al., Science 2023) to combine many proxy values with few labels.
    PROPOSAL (benchmark-in-the-loop; conflicts with the standing "no re-rank" rule -> needs the user's OK): stage 2
    builds the proxy shortlist (fine anchor grid, top-3 per budget box), then races the 3 on a VALIDATION RULER
    seed (seed 1, high-SNR tasks, 100-item chunks, stop when one leads significantly or all are within 0.5 pt),
    and reports on the untouched TEST seed 0 + LongBench. Expected cost ~1.5-2 RULER runs per budget.

140. STAGE 2 AS AN AUTOMATIC, FINE-GRAINED ANCHOR GRID (user, 2026-09-29: "stage 2 should be the automatic and
    fine-grained way of the grid anchors; find better or similar solutions than the grid"). GOAL: a stage 2 that
    needs no hand-chosen anchors and is >= the anchor grid in EVERY band. Two candidates running:
    (a) FINE ANCHOR GRID: the grid's own rule (lowest stage-1 loss member within +-half a step of each level) at
        4x resolution -- W levels every 0.0625 bits (33), KV every 0.125 (24-25) -> 792 / 825 pairs, measured in
        full (no predictor, no pruning; 129/130 showed model-based pruning drops real front cells). Every coarse
        level is a fine level, so the fine grid is a finer cover of the same plane; the final set is fine U coarse,
        hence >= the grid on the proxy by construction. Deterministic, budget-free, ~800 evaluations.
        save/awq_table/anchor_grid/<model>_smargin_fine, 6 shards per model.
    (b) HYBRID: composition + MAP-Elites level-switch local search, 50 x up to 200 rounds, 2% early stop (138).
    Then post_search per budget and RULER vs the coarse grid (seeds 0-2 where picks differ), per band.

139. MAIN RESULT, LOW BAND OVER 5-6 BUDGETS: THE PIPELINE BEATS THE ANCHOR GRID ON BOTH MODELS. (2026-09-29.)
    Low band = every budget below 4.6 (Llama) / 4.5 GiB (Qwen) at the original 10-budget grid PLUS the extra
    mid-points (4.26 / 4.44; 4.12 / 4.30 / 4.48); identical picks count as 0; differing picks on RULER seeds 0-2
    (1,950 paired samples each):
      Llama  4.17 +1.2  4.26 +5.5*  4.35 +2.8*  4.44 -0.8  4.53 0         pooled +1.72 [+1.08, +2.37] *
      Qwen   4.03 +4.3*  4.12 0  4.21 0  4.30 +0.8  4.39 0  4.48 0       pooled +0.84 [+0.50, +1.17] *
    Mid / high bands: identical picks or ties (120, 131). LongBench at the differing low budgets: one win, two
    ties, no loss (136). This is the per-band claim the project needed: stage 1 + NSGA stage 2 (anchor-grid
    DOE) > the anchor-grid baseline where the budget is tight, never worse elsewhere.

138. DO WE NEED A BETTER STAGE-2 SEARCH? (user, 2026-09-29.) Not a stronger optimizer of the same proxy: the grid is
    already at the proxy optimum per budget within document noise (130a, 133), stronger proxy search overfits the 8
    documents, and the pipeline's RULER wins (131; extra low budgets Llama 4.26 +5.51*, 4.44 -0.81, 4.62 +0.97)
    come from W/KV splits the proxy nearly ties, not from lower proxy loss. Document-robust aggregation does not
    help either (Qwen pool, per-document smargin over 32 docs: mean-8 1.31, mean-32 1.60, 75th pct 1.23, CVaR-25%
    1.28, median 1.45 regret -- all within noise). What a better stage 2 CAN buy is EFFICIENCY at equal RULER
    outcome (NSGA ~3,500 evals; composition 229 / 341 matched it on Llama, not on Qwen 4.03) so that a better but
    costlier objective becomes affordable. TEST (running): hybrid = composition (229 / 341) + 3 rounds x 100 of
    level-switch local search from its cell champions (tests/elite_search.py, MAP-Elites over the W/KV plane, no
    memory) -> 529 / 641 evals, then post_search RULER vs NSGA and grid per band.
    UPDATE (user: 'you can use 50 candidates x 200 iterations'): resubmitted as 200 rounds x 50 with the stage-2
    early-stop rule added to tests/elite_search.py (--early_stop_tol 0.02 --early_stop_window 20: stop when the
    cell elites improved < 2% over 20 rounds), jobs 1031305 / 1031306; seeds = the composition sets.

137. NARRATIVEQA (a second long-document type) AS THE OBJECTIVE: NO-GO. (2026-09-29; W/KV-split pools, RULER
    seed-1 labels; Llama 79/94 configs.) Pick regret all / low: Qwen gov 1.30 / 2.31, nqa smargin 1.13 / 1.50
    (paired -0.17 [-0.74, +0.31]), nqa jsd 1.23 / 1.93; Llama gov 1.29 / 2.64, nqa smargin 3.35 / 7.56, nqa jsd
    1.77 / 3.49, geo(gov, nqa) 1.43 / 3.49. Worse on Llama, noise on Qwen. (An early Llama read at 47 configs
    looked strongly positive -- partial pools mislead; decisions only on complete pools.)

136. THE LOW-BAND WIN CARRIES OVER TO LONGBENCH (Llama; Qwen pending). (2026-09-29.) Both picks of each
    low-band budget where the pipeline and the grid differ, LongBench (8 datasets, 2,200 examples),
    per-example paired, dataset-balanced bootstrap (pipeline - grid, points):
      Llama 4.17 GiB   +0.26 [-0.85, +1.38]      (RULER 3 seeds: +1.16 n.s.)
      Llama 4.35 GiB   +1.55 [+0.62, +2.52] *    (RULER 3 seeds: +2.76 *)  triviaqa +4.4, qasper +5.1, repobench +2.6
      Qwen  4.03 GiB   +0.43 [-0.62, +1.50]      (RULER 3 seeds: +4.27 *)  qasper +4.2, trec +3.0, code lcc -2.4
    LongBench: one significant win (Llama 4.35) and two ties, no loss -> the RULER win does not cost
    general long-context ability; on Qwen 4.03 the large RULER gain is RULER-specific (LongBench tie).

135. RACING ON THE PROXY WOULD HAVE ERASED THE PIPELINE'S BIGGEST RULER WIN; QUEUED: A SECOND DOCUMENT TYPE.
    (2026-09-29.) In 133's racing test the 16-document race at Qwen 4.03 GiB switched the pick from the NSGA
    archive's config to the GRID's config -- the pair whose RULER difference is +4.27 [+2.82, +5.73] in the
    pipeline's favour (131). Reducing the proxy's document noise moves picks toward the proxy optimum, which is
    the grid, and away from the W-heavier configs RULER prefers. So racing is not adopted; the evidence keeps
    pointing at the objective's W/KV pricing, not at search or selection noise.
    Queued: the same smargin on a second long-document type (narrativeqa stories, chat, 8K, answer window 512;
    nqa_smargin_pp512_s128_chat + its jsd twin) on both W/KV-split pools (Qwen 96 + 24 probe, Llama 94; RULER
    seed-1 labels), 214 jobs. Question: does another document type price W bits more like RULER than gov_report?

134. THE NEEDLE OBJECTIVE ALONE DOES NOT BEAT THE CURRENT ONE ON THE GRID'S CANDIDATES: NO-GO. (2026-09-29.)
    Same candidates (the grid's configs in each post_search box), pick by needle-mix smargin 16K instead of gov
    smargin; RULER seeds 0-2 for both picks where they differ (1,950 paired samples per box):
      Llama 4.89 +0.92 [+0.09, +1.79]*   5.07 -0.00   5.60 +0.13   5.78 -0.22      (low band: picks identical)
      Qwen  4.21 -0.58 [-1.91, +0.76]   4.93 -1.94 [-2.76, -1.06]*   5.48 +0.08
    One significant gain (Llama 4.89) and one significant loss (Qwen 4.93); the low band is unchanged on Llama
    and not improved on Qwen. Together with 130b (pool: low-band gains, mid-band and non-NIAH losses) the needle
    mix is a RULER-NIAH-specific signal, not a better long-context objective. The search objective stays gov
    smargin; the low-band win of the pipeline (131) remains the result.

133. WHAT A BETTER STAGE 2 ON THE STAGE-1 PRODUCT MUST FIX (user, 2026-09-29), and the first test.
    Evidence 120-132: (1) the product is near-separable and the grid (a discretised composition) is already at
    the proxy optimum per budget within document noise (130a: grid best/tied on held-out docs); (2) searching
    the proxy harder OVERFITS its 8 documents (NSGA -1.2% on search docs -> +1.3% on held-out); (3) the NSGA
    stage 2 still wins RULER in the low band (131) because its picks carry more W bits, which the gov objective
    underprices. So a better stage 2 is not a stronger optimizer of the same noisy number; it must (a) select
    under document noise and (b) use an objective that prices W like RULER. Established tools for (a): racing /
    successive halving over FRESH evaluation samples (F-Race, Birattari 2002; Jamieson & Talwalkar 2016),
    optimal computing budget allocation for Pareto sets under noise (MOCBA, Lee et al. 2010), and noise-aware
    acquisition (qNEHVI, Daulton et al. 2021); for the product structure: composition / grid anchors as the
    DOE (120) and small level-switch moves around them (EvoPress / elite search).
    TEST (a), racing selection: per post_search box, the NSGA archive's top-5 by the 8 search documents + the
    grid pick, re-measured on docs 8-15 (race) and 16-23 (fresh evaluation); pick by the 16-document mean vs
    the raw 8-document min, both scored on docs 16-23. Save save/awq_table/compose/<model>_racing, jobs
    1029519-522. Budget-free version if it helps: race the top-k per (wbits, eff_kv) cell.
    RESULT (loss on the FRESH docs 16-23, mean vs the grid's pick; post_search's +-0.5% boxes):
      Llama  NSGA raw 8-doc min -1.45%   race (16-doc mean) -2.53%   oracle of the 6 candidates -3.04%
      Qwen   NSGA raw 8-doc min -0.17%   race               -0.06%   oracle                      -0.64%
    Racing recovers ~2/3 of the oracle gap on Llama (better than raw in 3 boxes, worse in 2) and nothing on
    Qwen; with the post_search box rule (not the cap rule of 130a) the NSGA picks are NOT worse than the grid
    on fresh documents (-1.45 / -0.17%). Effects are ~1% of the proxy -- below what moves RULER (107) -- so
    racing is a cheap, principled final step but not the lever; no RULER run for it yet.
    Needle-vs-gov on the grid's box candidates: picks differ at Llama 4.89 / 5.07 / 5.60 / 5.78 GiB and Qwen
    4.21 / 4.93 / 5.48 GiB (box index -> budget corrected 2026-09-29 04:30); at Qwen 4.21 the needle picks MORE KV (2.56 W / 4.24 KV vs 2.68 / 2.58), against
    RULER's low-budget W preference (131). RULER seeds 0-2 for all 14 configs submitted (42 runs).

132. COMPOSITION ON RULER (seed 0, per budget; src38ac528d / src668f2b18) -- mixed; NSGA stage 2 stays default.
      Llama composition (229 evals) - grid     low +1.1 [+0.2, +2.1]*  (4.35 +3.4*)  mid -0.1  high 0.0
            composition - anchored NSGA         low +0.1 n.s.          mid +0.4     high 0.0
      Qwen  composition (341 evals) - grid      low -0.8 [-1.7, +0.0]   mid -0.1 (4.75 -1.6*)  high -0.1
            composition - anchored NSGA         low -1.5 [-2.5, -0.4]*  mid -0.1     high 0.0
    Composition ties the NSGA pipeline on Llama at 1/15 of the evaluations but loses to it on Qwen's low band
    (4.03 GiB -3.8*), consistent with its proxy losses (130a). Default stays the anchored NSGA stage 2 (131).
    Needle on the grid's own box candidates (Llama complete): the needle pick EQUALS the gov pick in all four
    low-band boxes and differs only at boxes 4 / 5 / 8 (4.89 / 5.07 / 5.60 GiB), where it chooses MORE KV and
    less W (3.04/3.17 vs 3.18/2.35, 3.31/3.17 vs 3.42/2.35, 3.78/4.14 vs 4.04/2.61). So on the grid's candidates
    the needle objective cannot move Llama's low band at all. RULER seeds 0-2 for the differing boxes of both
    models once Qwen's box measurements finish.

131. OUR PIPELINE BEATS THE ANCHOR GRID IN THE LOW BAND ON BOTH MODELS (3 RULER seeds, paired). (2026-09-29;
    pre-planned replication of 120 submitted 2026-09-28 before any seed-1/2 result was seen.) GOAL check: the
    two-stage pipeline (stage 1 + NSGA stage 2 with the anchor grid in its DOE, smargin, AWQ table, rotation)
    vs the anchor-grid baseline, per budget. Where the two picks are identical the difference is exactly 0;
    at the budgets where they differ both picks were re-run on RULER seeds 1 and 2 (correlation harness,
    both arms in the same harness per seed) and pooled with seed 0 (post_search) -> 1,950 paired samples:
      budget        anchored - grid per seed (0 / 1 / 2)     pooled [95% CI]
      Llama 4.17    +1.9 / +0.8 / +0.8                         +1.16 [-0.56, +2.97]
      Llama 4.35    +1.1 / +3.2 / +3.9                         +2.76 [+1.06, +4.36] *
      Llama 4.71    -0.5 / +1.0 / +1.6                         +0.69 [-0.18, +1.61]
      Llama 4.89    -1.0 / +0.7 / +0.3                         +0.03 [-0.84, +0.86]
      Qwen  4.03    +2.0 / +4.5 / +6.3                         +4.27 [+2.82, +5.73] *
      Qwen  5.30    -0.4 / -0.6 / +1.1                         +0.03 [-0.67, +0.70]
      LOW band, differing budgets:  Llama +1.96 [+0.65, +3.10] *   Qwen +4.27 [+2.76, +5.70] *
      (over ALL low-band budgets, identical picks counted as 0: Llama ~+1.3, Qwen ~+1.4)
    Mid / high bands: the picks are identical or tie. So with enough RULER samples the pipeline WINS where
    there is headroom (low budgets) and never loses. At every differing budget the pipeline's pick has MORE
    W bits and fewer KV bits than the grid's (Llama 4.17: 2.47/1.43 vs 2.44/1.61, 4.35: 2.65/1.68 vs 2.56/2.12;
    Qwen 4.03: 2.47/2.21 vs 2.44/2.58). Note the win is NOT explained by the proxy: on held-out documents those
    picks are 1-5% WORSE (130a) -- the W-over-KV direction RULER favours (113, 122 diagnosis) is doing it.

130. HELD-OUT DOCUMENTS: NO STAGE-2 METHOD BEATS THE GRID'S PER-BUDGET PICK ON THE PROXY; THE NEEDLE
    OBJECTIVE HELPS THE LOW BAND ON BOTH MODELS BUT IS NOT SIGNIFICANT OVERALL. (2026-09-29.)
    (a) Per-budget picks (memory <= budget) re-measured on held-out docs 8-15, mean vs the grid's pick:
          Llama  NSGA genome (3500 evals) +1.3%  (its search-doc -1.2% was the 8 documents)  composition +5.0%
          Qwen   NSGA identical picks      0.0%                                          composition +2.1%
        The grid's pick is the held-out best or tied at every Llama and Qwen budget but one (Llama 4.35,
        composition). Stage-2 search on the 8-document proxy overfits those documents (winner's curse):
        more candidates per budget -> a pick that is lower on the search documents only.
    (b) Needle objective on the full W/KV-split pools (RULER seed-1 labels; pick regret, RULER pts):
                                    all    low    mid    high   paired vs current [95% CI]     CV halves better
          Qwen  current gov         1.30   2.31   0.24   0.70
                needle smargin 16K  0.62   0.00   1.33   0.91   -0.67 [-1.80, +0.41]          90%
                geo(gov, needle 8K) 0.60   0.93   0.50   0.00   -0.70 [-1.52, -0.04]          99%
          Llama current gov         1.29   2.64   0.98   0.39
                needle smargin 16K  0.80   1.10   1.09   0.38   -0.49 [-2.77, +1.17]          61%
                geo(gov, needle 16K)1.18   2.64   1.09   0.07   -0.11 [-0.66, +0.52]          64%
        Low band: 2.31 -> 0.00 (Qwen), 2.64 -> 1.10 (Llama) -- the band where the grid can be beaten. But the
        gain sits on the NIAH tasks the proxy shares a generator with (Llama NIAH regret 1.77 -> 0.46, non-NIAH
        1.40 -> 2.22 WORSE), Qwen's mid band gets worse (0.24 -> 1.33), and no model/objective pair is
        significant except Qwen's geometric mean. Cheaper subsets from the per-prompt dumps (fewer tasks /
        prompts, 8K context) are within noise of each other on 12-15 windows -- no reliable cost cut.
    (c) Decisive, cheap test (running): the objective ALONE on the grid's own candidates -- needle smargin 16K
        for every grid config inside the post_search boxes (64 Llama / 59 Qwen, jobs from 1028924 / 1028988),
        pick per box by needle instead of gov, RULER seed 0 in the same harness for both picks where they
        differ, per-band paired CIs. No re-ranking: the whole box is selected by the one objective.

129. AWQ-TABLE REGIME: GENOME INPUTS ARE ENOUGH; THE LIVE W/KV-ONLY COMPOSITION LOSES TO THE GRID
    (2026-09-29; user: "PLS / embedded inputs exist because non-AWQ-table DOEs were small; with the AWQ table
    we can sample many configs, so why new inputs?" and "PSI is built for 1 W x many KV; we need a method
    for 1 W x 1 KV evaluations"). GOAL: the stage-2 method that gives the best per-budget picks.
    (a) Inputs, 200 held-out products, GP head (median / p90 |rel err|):
                        n=30         n=100        n=300        n=1000 (any config)
          Llama stage1  1.5 / 4.0    1.1 / 3.0    1.0 / 2.6    -
                plstyp  1.7 / 5.4    1.1 / 3.6    1.0 / 3.2    1.3 / 3.8
                selfpls 1.8 / 6.8    1.5 / 4.2    1.1 / 3.2    1.6 / 5.0
          Qwen  stage1  1.1 / 3.5    1.0 / 2.8    0.8 / 2.2    -
                plstyp  1.7 / 4.7    1.1 / 2.7    0.9 / 2.9    1.1 / 2.8
                hist    2.3 / 7.9    1.5 / 4.6    1.2 / 3.1    1.9 / 4.5   (Llama)
                hist    2.3 / 7.8    1.6 / 5.5    1.2 / 4.3    1.4 / 3.7   (Qwen)
          stage1+plstyp 1.3 / 3.9 / 1.2 / 3.3 / 0.9 / 2.7 (Llama); 1.3 / 4.3 / 0.9 / 2.7 / 0.8 / 2.3 (Qwen)
        All embedded inputs converge to ~1-1.5% by n=300-1000; combining stage-1 values with PLS adds
        nothing beyond either alone. With 128's genome GP reaching 1.5 / 1.2 at n=1000, the
        embedded inputs only buy SAMPLE EFFICIENCY; at ~25 s per AWQ-table eval a 1-3k-eval stage 2 is
        7-24 GPU-h, so for the current objective the genome inputs are sufficient -- the user is right.
    (b) Live composition (125-127: 30 calibration + one GP-predicted pair per 0.0625 x 0.125 cell, eps=2%
        pruning; 229 / 341 evals). Best search-document smargin with memory <= budget, mean vs grid:
          Llama  grid 0.0%   NSGA genome (3500 evals) -1.2%   composition +1.9%  (5.78 GiB +15%)
          Qwen   grid 0.0%   NSGA genome                0.0%   composition +2.0%  (4.57 GiB  +9%)
        Cause: the eps-pruning dropped the high-KV cells at high W (Llama wbits 4.04: grid has KV 4.12 at
        loss 0.266, composition only KV <= 2.75 at 0.305; Qwen wbits 3.05: KV 4.05 at 0.577 vs 2.35 at
        0.629) -- the GP under-predicts what KV bits buy where losses are small, and a RELATIVE 2% prune
        threshold below the model's error there turns that into missing front cells. The earlier
        'composition wins' (123) was a budget-targeted diagnostic (8 pairs per memory window) and does not
        carry over to the budget-free cover. RETRACTED as the default stage 2; kept only as the option for an
        EXPENSIVE objective (needle ~2 min/eval: 3.5k evals = ~117 GPU-h), and then with sigma-aware pruning.
    (c) 1 W x 1 KV search: the offline strategy simulation (scratchpad pair_bo_sim.py) was not informative
        (plane-resolution-dominated metric; the mean-only greedy stalled) and was stopped -- no conclusion.
    Pending: held-out docs for the per-budget picks (1028863 / 864); RULER of the composition picks (post_search
    1028838-862) -- its picks are W-heavy / KV-light, which RULER favoured on Qwen (113), so it is a test of
    the proxy as much as of the search.

128. IS THE STAGE-1-INPUT PREDICTOR MORE HEURISTIC THAN A GENOME-INPUT SURROGATE? (user, 2026-09-28)
    The 4 inputs (log f, log g, wbits, eff_kvbits) encode an ASSUMPTION: the joint loss depends on the
    W config mainly through its stage-1 loss f and on the KV config through g (a sufficient-statistic /
    low-dimensional-index assumption). It is the multi-fidelity construction of NARGP (Perdikaris et al.
    2017: the cheaper source's output is an INPUT of the expensive model's GP) and of composite BO
    (Astudillo & Frazier 2019), justified here by the measured separability (analysis/v5; 123 R2 0.99).
    A genome surrogate is not assumption-free either (a stationary kernel over 308-352 per-module genes).
    Test: 200 random measured products held out; genome models (per-module encoding of tests/elite_search
    .genome, the NSGA stage-2 / stage-1 surrogate form) may train on ANY measured joint config (~5.3k),
    the stage-1-input GP only on products. |rel err| median / p90 on the 200:
      n train               30            100           300           1000
      Llama stage-1 GP   1.5 / 4.0     1.1 / 3.0     1.0 / 2.6      (n/a)
            genome RBF  11.6 / 27.0    5.4 / 16.8   11.7 / 37.5    1.7 / 4.2
            genome GP    7.4 / 19.9    2.4 /  6.2    2.3 /  6.9    1.5 / 3.9
            hybrid       1.4 /  3.9    1.5 /  3.5    1.1 /  2.8    (stage-1 GP + genome RBF on its residual)
      Qwen  stage-1 GP   1.1 / 3.5     1.0 / 2.8     0.8 / 2.2      (n/a)
            genome RBF  10.3 / 26.8   10.8 / 34.1   20.2 / 55.3    1.4 / 3.8
            genome GP    4.2 / 10.7    2.5 /  6.3    2.5 /  6.4    1.2 / 3.3
            hybrid       1.2 /  3.3    1.2 /  3.4    1.2 /  3.2
    A genome surrogate needs ~1,000 joint measurements to reach what the stage-1-input GP reaches with
    30 (the cubic RBF is also unstable at 300); and the genome explains NONE of the stage-1-input GP's
    residual (hybrid = no gain), i.e. at these data sizes there is no genome-level interaction left that a
    genome model could learn. The assumption is testable and holds for the stage-1 objective. It will NOT
    automatically hold for a different joint objective (needle): there the inputs should be the hybrid
    (stage-1 values + structural / genome features, NARGP-style) and this test repeated.
    (Caveat: genome models trained mostly on stage-2 / elite configs, a different distribution from the
    product test set; in the real use case stage 2 predicts products, so this is the relevant test.)

127. WHY A GP, AND WHICH INPUTS (user, 2026-09-28). 20 calibration designs of 30 grid pairs (10 maximin
    with random start, 10 random), tested on the other 506 / 508 measured products; median over designs
    of |rel err| median / p90 / max, and the eps-pruning DECISION (comparable test pairs, is L_q <= 1.02
    L_p?) accuracy / false-prune rate (a false prune would skip a real front point):
                                           Llama                           Qwen
      additive raw L=a+bf+cg (3 coef)      2.8 / 7.1 / 15%  .992/.006      1.7 / 4.3 / 27%  .997/.002
      poly2 (log f, log g)                 3.3 / 7.4 / 33%  .981/.017      1.8 / 4.6 / 16%  .997/.002
      poly3 (log f, log g)                 2.8 / 8.4 /269%  .968/.030      1.6 / 5.2 /235%  .997/.002
      poly2 + wbits, eff_kv                2.0 / 5.2 / 20%  .990/.008      1.7 / 4.4 / 36%  .998/.001
      RBF cubic+linear tail, 2 inputs      3.9 /12.1 / 39%  .981/.017      1.5 / 4.5 / 35%  .997/.002
      RBF cubic+linear tail, 4 inputs      1.6 / 5.0 / 23%  .995/.002      1.3 / 3.7 / 36%  .998/.001
      random forest / GBM / kNN / MLP      5-8 / 16-21 / 43-61%  .95-.98   4.5-7.5 / 13-23 / 64-69%
      GP Matern-5/2 ARD, 2 inputs          2.5 / 6.1 / 23%  .989/.009      1.4 / 4.0 / 25%  .997/.002
      GP Matern-5/2 ARD, 4 inputs          1.4 / 4.4 / 17%  .993/.004      1.2 / 3.4 / 24%  .998/.001
      GP Matern-3/2 ARD, 4 inputs          1.4 / 4.3 / 19%  .996/.001      1.2 / 3.5 / 26%  .998/.001
      GP squared-exp ARD, 4 inputs         1.5 / 4.4 / 15%  .987/.010      1.2 / 3.8 / 33%  .998/.001
      GP Matern-5/2, 4 + 6 structural      1.6 / 4.7 / 20%  .994/.003      1.3 / 3.7 / 33%  .997/.001
    (a) The INPUTS matter more than the family: adding (wbits, eff_kv) to (log f, log g) cuts the GP's
        Llama error 2.5 -> 1.4%; the six structural features (attention / MLP W bits, K / V bits, K / V
        kept dims) add nothing for this objective.
    (b) Smooth interpolators on the 4 inputs (GP, cubic RBF) form one class; data-hungry learners (trees,
        kNN, MLP) are 3-5x worse with 30 points; high-order polynomials blow up off-range.
    (c) GP over the 4-input RBF: similar median, smaller worst case (17 vs 23% / 24 vs 36%), and a
        calibrated posterior sd (2-sd coverage 96-97%, 126) that the verify step and conservative pruning
        need; Matern 3/2 vs 5/2 is a tie. Pruning is safe for both (false-prune <= 0.4%).
    (d) The 3-coefficient additive model is a strong, interpretable fallback (2.8 / 1.7% median) -- the
        separability of stage 1 again.

126. WHICH PREDICTOR FOR THE COMPOSITION (user question, 2026-09-28). The composition predictor maps a
    pair's stage-1 values to its joint loss; it drives BOTH the per-cell choice and the eps-pruning, so
    a blow-up off the calibration range silently prunes real front cells. Fit on 30 maximin grid pairs,
    tested on every OTHER measured product (506 Llama / 508 Qwen; grid rest + stage-2 + elite):
      predictor (log L target)                          Llama median/p90/max    Qwen median/p90/max
      linear in (log f, log g)            3 coef         5.9 / 19.2 /  70%       5.9 / 16.9 / 114%
      quadratic                           6 coef         3.3 /  7.4 /  31%       1.9 /  4.7 /  16%
      cubic (used in the first 125 run)  10 coef         2.3 /  6.2 /  86%       1.8 /  6.0 / 503%
      quadratic + wbits + eff_kv          8 coef         2.0 /  4.9 /  16%       1.7 /  4.4 /  57%
      GP Matern-5/2 ARD (log f, log g)                   2.5 /  5.9 /  22%       1.4 /  4.0 /  13%
      GP Matern-5/2 ARD (log f, log g, wbits, eff_kv)    1.6 /  5.4 /  19%       1.3 /  3.7 /  10%
    GP 2-sd band covers 97% / 96% of the test products -> calibrated uncertainty for a verify step.
    DECISION: the GP on (log f, log g, wbits, eff_kv) is the composition predictor (tests/anchor_grid.py
    --predictor gp, default); the cubic run was cancelled before any job started. Re-selection with the
    GP: 203 / 322 cells after eps=2% -> 199 / 311 new pairs (+30 calibration) = 229 / 341 joint
    evaluations, jobs 1028493-500. Other predictors in the pipeline are unchanged: stage 1 = RBF on the
    per-axis genome (search.py), post_search selects by MEASURED loss (no predictor).

125. STAGE 2 IN THE W/KV SPACE ONLY (user, 2026-09-28: "stage 2 does not consider memory budgets, only
    the W/KV space"). GOAL unchanged (measure the joint values any later budget selection needs), but the
    cover rule may not use memory, budgets or context lengths -- 124's iso-memory lines are replaced.
    Target = the joint front in (loss, wbits, eff_kvbits). Budget-free score FRONT REGRET = mean over the
    universe's front points p of min{L_q / L_p - 1 : q measured, wbits_q <= wbits_p + dw, eff_kv_q <=
    eff_kv_p + dk} (no such q = 100%); it bounds the regret of ANY later selection that is monotone in
    (wbits, eff_kvbits). Tolerance dw 0.03125 / dk 0.0625 (a quarter grid step, ~ the post_search box).
    Offline (universe = 536 / 538 measured products, 445 / 480 of them on the front):
                                                  Llama B / regret mean, p90    Qwen
      real anchor grid (17 x 13 levels)             221   9.8 / 14.9           221   9.4 / 13.4
      compose, cells 0.125 x 0.25, eps 0            124   6.1 / 14.7           186   4.3 / 12.0
      compose, cells 0.0625 x 0.125, eps 0          237  -0.2 /  4.6           303   0.9 /  3.6
      compose, cells 0.0625 x 0.125, eps 1%         188   0.7 /  6.6           246   1.3 /  4.7
      compose, cells 0.0625 x 0.125, eps 2%         154   1.5 /  8.2           197   2.2 /  6.9
    The grid's weakness in W/KV terms is RESOLUTION: a front point between its levels can only be served
    by a lower level. Composition makes a fine cover cheap because each cell costs one measurement of its
    predicted-best pair, and eps-Pareto pruning (drop a cell when a cell with <= bits on both axes is
    predicted within 1+eps; Laumanns et al. 2002 eps-dominance archives, Papadimitriou & Yannakakis 2000
    eps-Pareto sets) skips the saturated high-bit region where more bits buy < eps.
    Calibration size (fit on a maximin subset of the grid, predict the other grid pairs): n=30, cubic ->
    median 2.5% / 1.4%, max 8% / 8%; n=20 cubic max 13% / 10%; linear-in-logs is 5% median, too coarse.
    LIVE (tests/anchor_grid.py --compose, W/KV-only rewrite): 30 calibration pairs + 792 / 858 non-empty
    0.0625 x 0.125 cells -> 234 / 343 after eps=2% -> 228 / 333 new pairs (jobs 1028277-284); total cost
    258 / 363 joint evaluations vs grid 221, NSGA 3,500, elite 5,100. Next: post_search on calibration +
    composed, RULER per band vs the grid (paired), proxy on held-out documents.
    (The memory-line version of 123/124 is withdrawn as a method; its 106 measured Llama pairs stay as data.)

124. HOW TO SPEND THE JOINT MEASUREMENTS ON THE STAGE-1 PRODUCT (user, 2026-09-28: "stage 2 exists to
    MEASURE joint W/KV values; how do we do that efficiently?"). GOAL: get the joint values that the
    per-budget selection needs (the front over (wbits, eff_kvbits) at every context length) with as
    few joint evaluations as possible, so that an expensive, RULER-aligned objective becomes affordable.
    Offline simulation (scratchpad measure_alloc*.py): universe = the 536 / 538 measured products
    (grid + stage-2 + elite; composed pairs EXCLUDED to avoid circularity), a strategy may only reveal
    universe members; score = mean regret (% of loss) of its best measured pair on 144 iso-memory
    lines (6 context lengths 4K-128K x 24 levels; an uncovered line counts 100%), 10 seeds:
                                       B = 60     100     150     221
      Llama  random                        25.7   12.1    6.3     2.9
             factorial (quantile levels)   27.6   20.2    8.0     4.0
             REAL anchor grid (221)                               1.17
             compose-1 (n0=20 space-fill)  15.7    4.8    0.81    ~0.6
             eps-PAL-style (max sd)        24.9   13.1    6.9     2.9
             EI per line (adaptive)        19.5    8.5    1.8     0.52
      Qwen   random                        14.7    6.1    3.8     2.1
             factorial                     19.8   11.2   10.7     3.2
             REAL anchor grid (221)                               0.65
             compose-1 (n0=20)             11.5    5.2    0.34    ~0.15
             eps-PAL-style                 24.8    9.8    4.0     1.5
             EI per line                   17.2    6.5    1.6     0.13
    (a) A 10-20-point calibration design + ONE predicted-best pair per line beats the real grid with
        150 instead of 221 evaluations (0.81 vs 1.17 / 0.34 vs 0.65) and n0 = 10-20 is enough; more
        calibration points only take slots from the lines.
    (b) Uncertainty-driven exploration (eps-PAL's max-variance rule) is WORSE here: it classifies the
        whole front, while selection needs only each line's best; adaptive EI per line ties the
        one-shot composition (the model is already accurate to ~2%, below the documents' noise).
    Related work that fits this structure: compositional DSE / Pareto algebra (COSMOS, Piccolboni et
    al. TECS 2017: component-level Pareto sets composed at system level, only the needed system points
    synthesised; Geilen & Basten 2007); active Pareto-set learning on a finite design pool (eps-PAL,
    Zuluaga, Krause & Pueschel JMLR 2016); grey-box / composite BO when the inner functions are known
    (Astudillo & Frazier ICML 2019; grey-box tutorial 2022) -- here f and g are ALREADY measured, so
    only a low-dimensional outer map phi(f, g) is learned; best-arm identification with a linear
    (structured) model (Soare et al. NeurIPS 2014) for the verify step; multi-fidelity co-kriging
    (Kennedy & O'Hagan 2000) when the joint objective differs from the stage-1 one (needle vs gov).
    PROPOSED STAGE 2 = compose -> calibrate (10-20) -> one pair per iso-memory line over the context
    range (~150) -> verify only lines whose runner-up could beat the measured pair by > eps (eps = the
    objective's document noise, ~1-2%) -> post_search. ~170-200 joint evaluations vs grid 221 /
    NSGA 3,500 / elite 5,100. Caveats: the offline universe is small and biased toward near-front
    configs; the live test (123 METHOD, 212 / 237 pairs) and its RULER per band are the real check.

123. IS STAGE 2 THE RIGHT TOOL FOR THE STAGE-1 CARTESIAN PRODUCT? MOSTLY NOT (user question,
    2026-09-28). GOAL: the pipeline must beat the anchor grid per band; this asks whether the stage-2
    ALGORITHM fits the space it searches. W and KV touch disjoint modules, so every joint config is a
    product (W config, KV config), memory is exactly additive, and stage 1 already measured 5,015 W x
    2,158 KV (Llama) / 2,727 x 1,992 (Qwen) members = 10.8M / 5.4M composable pairs.
    (a) Stage-1 values alone predict the joint objective of a product: on the 536 / 538 measured exact
        products (grid + MCKP + stage-2 + elite archives), L ~ a + f + b*g (f = W member's smargin at
        KV 4-bit, g = KV member's at W 4-bit) has R2 0.995 / 0.992; with a log interaction term
        R2 0.993 / 0.993, 5-fold CV relative error median 2.5% / 1.6% (p90 9.3% / 4.4%); in-box tau
        0.72 / 0.91 and pick regret 2.9% / 0.5% of the loss. The product space is near-separable
        (the Sobol / ANOVA result of analysis/v5, now on the deployed AWQ-table + rotation stack).
    (b) The current stage 2 (NSGA-III on the 336-gene genome, RBF surrogate, axis-block crossover +
        per-gene knowledge mutation) spends ~90% of its measurements OFF the product (only 536 of 5,365
        measured Llama configs are products) and the best off-product config per memory window beats
        the best measured product by only 1.1% of the loss on Llama and -0.2% on Qwen. The RBF re-learns
        f + g from scratch in 336 dims and throws away the ~7k stage-1 measurements.
    (c) The anchor grid IS a discretised Pareto-algebra composition: under a model monotone in f and g,
        the best pair inside a (wbits-bin x eff_kv-bin) cell is (best W of the bin) x (best KV of the
        bin), which is the grid's anchor rule. That is why it is hard to beat: it already solves the
        separable part; only resolution and the small interaction are left.
    Well-known approaches for this structure: Pareto algebra / compositional DSE (product -> additive
    cost -> Pareto minimisation; Geilen & Basten 2007); multi-fidelity co-kriging with the stage-1 values
    as the cheap source and a learned discrepancy (Kennedy & O'Hagan 2000); additive / Cartesian-product
    kernels for BO (Duvenaud 2011, Kandasamy 2015, COMBO: Oh 2019); low-rank matrix completion / matrix
    bandits over pairs (Fusi 2018, Katariya 2017); local search with small moves from the composed
    optimum for the interaction (EvoPress 2024).
    TEST (running): per memory window, the top-8 composed pairs by the calibrated model (diversity: each
    member <= 2x) = 96 Llama / 88 Qwen measurements (save/awq_table/compose/<model>_top8, jobs
    1027640-643) vs the best of the ~5k stage-2 + elite measurements, then held-out docs 8-15 for the
    per-window champions of every method (winner's curse on the 8 search documents).
    RESULT (search documents, best smargin per memory window, mean % vs grid; windows won):
                             evals   Llama          Qwen
      grid                    221    0.0            0.0
      grid + MCKP             ~620  -1.6           0.0
      NSGA anchored stage 2  ~3500  -1.9  (1/12)  -0.8  (1/11)
      elite search r2        ~5100  -3.5  (5/12)  -1.5  (3/11)
      COMPOSED top-8        96 / 88 -2.9  (7/12)  -2.3  (8/11)
    ~90 composed measurements with NO search beat the 3,500-eval NSGA stage 2 on both models and
    match / beat the 5,100-eval elite search on Qwen; they lose only at Llama's top budgets
    (5.34-5.80 GiB), where the calibration (fit mostly on large losses) is off. The product space
    is solved by composition; GA search buys little. Held-out docs 8-15 for the 37 / 31 unique
    per-window champions: jobs 1027799 / 1027800.
    HELD-OUT (docs 8-15, same per-window champions re-measured; mean % vs grid, windows won):
      Llama: NSGA -0.9 (0/12)  elite -2.1 (2/12)  COMPOSED -2.6 (10/12)
      Qwen : NSGA -0.6 (6/11)  elite -0.8 (6/11)  COMPOSED -1.1 (4/11)   (ties counted for all)
    The search-document gains of NSGA / elite shrink on held-out documents (winner's curse of picking
    the best of ~300 per window on the same 8 documents: Llama -1.9 -> -0.9, -3.5 -> -2.1) while the
    composed picks keep theirs (-2.9 -> -2.6): selecting by a model fitted on stage-1 values does not
    overfit the search documents. Composition >= elite >= NSGA at 1/40 - 1/50 of the evaluations.
    Calibration form: a cubic response surface in (log f, log g) has CV median error 2.0% / 1.4%
    (bilinear 2.7% / 2.3%); the smallest-loss tercile (high budgets) stays hardest (3.4% on Llama).
    METHOD (tests/anchor_grid.py --compose): calibrate on the measured grid only (221 products;
    CV 2.6% / 1.2%), compose all 10.8M / 5.4M pairs, keep the predicted-best pair on each of 48
    iso-memory lines for context lengths 4K-128K (a front over the (wbits, eff_kvbits) plane, not a
    budget target) -> 212 / 237 new pairs (jobs 1027933-940); then post_search on grid + composed
    and RULER per band vs the grid.

122. LENGTH- AND TASK-ALIGNED OBJECTIVES ON THE ROTATED QWEN POOL (queued 2026-09-28). GOAL: an
    objective that ranks candidates inside a budget like RULER@16K, so our stage-2 pick beats the
    anchor-grid baseline in the low band (121: the pick regret there is 2-4 pts, RULER's own
    seed-to-seed regret 0-0.3). Two families never measured under rotation:
      (a) gov teacher distance at the RULER length: gov_{smargin,margin,jsd}_pp512_s128_chat_sl16384
          (on the unrotated Qwen pool the 16K jsd twin already beat the 8K one in-box, regret 0.89
          vs 1.43, but margin-8K was 0.67 there and 16K margin was never measured);
      (b) long HARD needles: needle_mix_{smargin,jsd,nll}_pp64_s16_chat_sl16384 = teacher-forced
          answer of a 5-task NIAH mix (single_3, multikey_2/3, multivalue, multiquery; 8 each) at
          16384 under the chat template, generator seed 7 (disjoint from the RULER seeds 0 = eval,
          1 = pool labels). The legacy needle_* names are niah_multikey_2 at 2048 tokens, where
          every config retrieves (tau ~0.1). The probe's mis-ranked pairs differ exactly on these
          tasks (4.03 GiB: proxy pick vs RULER-best: multikey_3 17 vs 41, multivalue 75 vs 86,
          single_3 84 vs 94). correlation.py now reads `needle_*` overrides from the task spec.
    Jobs: (a) 1026135-1026254 (120), (b) canaries 1026263 (probe) / 1026264 (pool) then the rest.
    RESULT (a), 115/120 configs (5 AWQ-NaN / illegal-instruction node failures resubmitted):
      candidate (tau / regret)        all          low          mid          high    CV vs current (same halves)
      gov smargin pp512 8K (current)  0.40 / 1.30  0.32 / 2.07  0.39 / 0.20  0.64 / 0.70
      gov smargin pp512 16K           0.38 / 1.36  0.29 / 1.76  0.30 / 1.05  0.74 / 0.69  1.37 vs 1.34 (47% better)
      gov margin  pp512 16K           0.42 / 1.48  0.32 / 2.16  0.30 / 1.05  0.81 / 0.24  1.50 vs 1.34 (30%)
      gov jsd     pp512 16K           0.35 / 1.34  0.25 / 1.86  0.29 / 0.81  0.69 / 0.69  1.36 vs 1.34 (50%)
    The RULER length does not fix the in-box ranking under rotation (the unrotated-pool gain of
    16K jsd does not carry over); it costs 2x per eval. (a) = NO-GO.
    Side check: the correlation harness reproduces post_search's RULER on the same arch and prompts
    (Qwen MCKP 4.03 GiB: 69.4 vs 69.6, 650/650 prompts shared) but 10% of per-sample scores flip
    between the two runs (kernel / AWQ-calibration nondeterminism) -> run noise is part of every
    per-budget CI.
    Decision rule: adopt only if CV pick regret (window halves) beats the current smargin on this
    pool AND the low band improves; then re-score the archives and re-pick (no RULER re-rank).
    DIAGNOSIS (what the gov objective mis-prices inside a budget; 120 configs, 15 windows, features
    window-demeaned and standardised, least squares):
      std. coef          w_attn  w_mlp  k_bits  v_bits  k_keep  v_keep   R2
      RULER (seed 1)     +0.53   +0.18  +0.66   -0.39   +0.42   -0.20   0.38
      -log smargin       +0.10   +0.31  +0.65   -0.62   +0.45   +0.49   0.66
    (raw within-window corr with RULER / with the objective: w_attn +0.45 / -0.11, v_keep +0.14 /
    +0.71.) K precision is priced right. The objective IGNORES attention-projection weight bits,
    which RULER rewards most, and OVER-VALUES keeping V channels (ThinK V pruning), which RULER
    does not. Mechanism consistent with retrieval: q/k/v/o weights route attention over 16K
    tokens, while the gov answer tokens lean on MLP knowledge and V content. The needle mix (b)
    is the objective that should see attention-routing damage; no re-weighting fix is applied.

121. PROXY CONSENSUS AND TOKEN-LEVEL VARIANTS: NO-GO; BUT THE LOW-BAND GAP IS REAL, NOT RULER NOISE.
    (2026-09-28.) Purpose: every stage-2 variant ties the anchor-grid baseline because the search
    objective cannot separate near-ties inside a budget (119); if a better in-box ranking exists
    among signals we already measure, the pipeline could beat the grid with no new GPU cost.
    (a) Rank-average consensus of gov proxies. Rotated Qwen pool (119's 120 configs): in-sample
        best 3-way ensemble regret 0.48 (low 0.56); fixed consensus (smargin pp512_s128 + margin
        pp128_s32 + jsd pp128_s32) CV regret 0.85 vs current 1.21. But on the two unrotated
        200-arch pools it LOSES: Llama CV 1.03 vs current single 0.85, Qwen 1.25 vs 0.64, and the
        CV-chosen ensemble overfits (1.24 / 0.89). Not robust across pools -> NO-GO.
    (b) 36 aggregations of the per-token dumps (gov_tok_pp128_s32_chat_n32, 8 and 32 docs):
        jsd, margin, smargin, flip, top-5 TV, KL, dCE, CE, each also restricted to confident
        (p_top1 > 0.5 / 0.9) or unconfident tokens. Best overall smargin|p_top1>0.9 [32 docs]
        1.10 (low 1.59) vs current 1.30 (low 2.31), but CV over window halves picks a variant
        that is WORSE than the current one in 82% of splits (1.52 vs 1.26). The teacher-forced
        token family is exhausted on this pool.
    (c) Headroom check: on the probe (3 budgets x 8 W/KV splits, RULER at seeds 0 AND 1) the
        seed-0 RULER ranking predicts the seed-1 one with tau 0.71 / 0.71 / 0.79 and pick regret
        0.00 / 0.00 / 0.32, while smargin's regret is 4.66 / 3.02 / 2.51. So the low-band loss is
        a real ranking error of the objective, not label noise: a better objective can win there.
    (d) What the objective misses (probe 4.03 GiB, proxy pick idx 3 vs RULER-best idx 18 = MCKP's
        pick): same budget, smargin 1.173 vs 1.362, RULER 64.1 vs 69.6; idx 18 keeps K at 3-4 bits
        with almost no K pruning and puts V at 2 bits, and wins on UUID/number retrieval
        (multikey_3 17 -> 41, multivalue 75 -> 86, single_3 84 -> 94, vt 70 -> 77). RULER failure
        modes: the RULER-worse configs are 'unsure' (flat distribution) more often (21.7 vs 18.3%),
        repetition is only large for the worst config (13.4%). -> finding 122 tests objectives
        aligned to that length and task structure.

120. ANCHORS IN THE STAGE-2 DOE: ROBUST (never worse than the grid in any band), NOT A WIN.
    (2026-09-28, user question; per-budget paired RULER diffs, * = CI excl. 0.) Runs 1016002/003
    (NSGA stage 2, DOE = measured anchor grid + random fill to 500) vs the unseeded stage 2 and
    vs the grid baseline:
      Llama anchored - grid       +1.9 +1.1 0.0 -0.5 -1.0 0.0 ...0   | low +1.0 [-0.4,+2.4] mid -0.5 n.s. high 0
      Llama anchored - unseeded   -4.7* +4.7* 0.0 +0.3 -3.3* ...     | low 0.0, mid -1.0* [-1.8,-0.2]
      Qwen  anchored - grid       +2.0 0.0 0.0 0.0 0.0 0.0 0.0 -0.4 0 0 | low +0.7 [-0.3,+1.5] mid 0 high -0.1
      Qwen  anchored - unseeded   +3.9* +3.5* -0.2 +1.1 +2.9* ...    | low +2.4* [+1.1,+3.8] mid +1.5* [+0.8,+2.3]
    On Qwen the anchors remove the unseeded pipeline's significant low/mid-band losses; on both
    models the anchored method is never significantly below the grid baseline in any budget or
    band, with small non-significant gains in the low band (Llama +1.0, Qwen +0.7). It is not a
    significant win: the search rarely finds proxy-better configs than the anchors (105) and the
    proxy cannot separate near-ties in the low band (119). On Llama the unseeded run's lucky
    4.17 / 4.89 GiB picks (+6.6 / +2.3 vs grid) are not reproduced. Cost: the anchors replace
    random DOE points (DOE stays 500), so it is free. DECISION: anchors in the DOE become the
    default stage-2 initialisation (robustness), with the ceiling caveat stated.

119. ROTATED QWEN POOL RESULT: NO CANDIDATE OBJECTIVE BEATS THE CURRENT ONE; THE LOW BAND HAS A
    TEACHER-DISTANCE CEILING. (2026-09-28; 120 configs = 96 pool + 24 probe, 15 windows of 8,
    RULER seed-1 labels, AWQ table + rotation.) GOAL reminder: the objective must rank candidates
    within a budget like RULER so the search's pick is the budget's best architecture.
      candidate (in-box tau / pick regret)  all          low <4.5     mid 4.5-5.0  high >=5.0
      gov smargin pp512_s128 (current)       0.40 / 1.30  0.32 / 2.07  0.39 / 0.20  0.64 / 0.70
      gov margin pp128_s32                   0.43 / 1.15  0.47 / 1.56  0.27 / 0.99  0.60 / 0.69
      gov jsd pp128_s32                      0.40 / 1.03  0.37 / 1.73  0.29 / 0.38  0.60 / 0.75
      gov margin pp128_s128                  0.44 / 1.04  0.40 / 1.59  0.29 / 0.62  0.71 / 0.69
      other gov / wt2 / 32-doc variants      0.38-0.46 / 1.2-1.7 (low 1.7-2.6)
      needle nll / jsd                       0.18-0.23 / 1.5-2.7 (low band tau -0.12..0.11)
      -wbits ("more W", 113)                -0.09 / 5.12  0.20 / 3.62 -0.24 / 1.84 -0.67 / 13.5
    (a) Re-selection does not pay: choosing the best candidate on half the windows and scoring on
        the other half gives regret 1.54 vs the current objective's 1.26 (200 splits). The gov
        teacher-distance proxies are interchangeable within noise; the current one stays.
    (b) The probe's "more W wins" does not hold across the full pool (tau -0.09 overall, -0.67 in
        the high band): 113's effect was local to the probe's configs -- confirms 116.
    (c) The limit is the proxy family, not its calibration: in the low band no teacher-distance
        objective exceeds tau ~0.47 and all leave ~1.6-2.6 RULER pts of pick regret -- the size
        of the per-band gaps between our method, the grid and MCKP (117). Beating the grid in the
        low band needs a signal of a different kind at the final selection among near-ties
        (e.g. a task-grounded check), which the user has ruled out so far (no re-ranking).

118. ROTATED QWEN CORRELATION POOL -- re-selecting Qwen's search objective under deployment
    conditions. (2026-09-28, user: "test Qwen correlation".)
    GOAL (unchanged): for every memory budget, the two-stage search must find the architecture
    that is best on RULER@16K; the search can only do that if its objective ranks candidates
    WITHIN a budget the way RULER does. INTENTION of this test: Qwen's objective (gov smargin
    pp512_s128) was chosen on a pool measured WITHOUT KV rotation and with HQQ-era candidates;
    the pipeline now runs AWQ-table + rotation, and on Qwen's low/mid bands our picks lose to the
    anchor-grid baseline (117) while configs the proxy rates 12-16 % worse win on RULER (111-113).
    MOTIVATION: fix the cause (the objective's calibration) with the project's own principled
    selection procedure (in-box tau + pick regret on a labelled pool, findings 26-29) instead of
    a hand-set correction (116).
    DESIGN: 96 configs from the measured Qwen archives (grid U MCKP U stage 2 U elite, all
    AWQ-table + rotation), 12 memory windows 4.00-5.35 GiB (+-1 %), per window the best-smargin
    config in each of 5 wbits bins + 3 random (so the pool spans the W/KV split the selection
    has to arbitrate); + the 24-config probe (112). Labels: RULER@16K with SEED 1 (prompts
    disjoint from the seed-0 evaluation). Candidate objectives measured on every config: gov
    {smargin, margin, jsd} x {pp512_s128, pp128_s32}, gov margin pp128_s128, 32-doc smargin /
    margin, needle {nll, jsd pp128_s32, jsd pp512_s128}, wt2 {margin, jsd} pp512_s128, and the
    32-doc per-token dump (offline variants). Pool: save/awq_table/2609280220_Qwen..._rotpool,
    m_rot_s1; 96 jobs. Readout: per-window in-box tau and pick regret per candidate, per band.

117. PER-BUDGET READING vs THE ANCHOR-GRID BASELINE (user: the grid is a BASELINE, and read the
    memory bands, not the mean). RULER difference vs grid, paired over 650 samples, * = CI excl. 0:
      LLAMA GiB      4.17  4.35  4.53  4.71  4.89  5.07  5.24  5.42  5.60  5.78 | low<4.6  mid  high
      pipeline       +6.6* -3.6* -0.0  -0.8  +2.3* -0.0  -0.1  +1.1  -0.7   0.0 | +1.0 +0.5 +0.1 (all n.s.)
      MCKP          -21.0*-16.2* -7.6* -2.8* -0.8  -2.9* -2.9* -1.5* -1.4* -1.6*| -14.9* -2.2* -1.9*
      NSGA3-500     -17.7*-12.6* -4.8*-11.8* -7.8* -0.4  -1.7* -1.1  -0.7  -0.9 | -11.7* -6.6* -1.1*
      QWEN GiB       4.03  4.21  4.39  4.57  4.75  4.93  5.11  5.30  5.48  5.66 | low<4.5  mid  high
      pipeline       -1.9  -3.5*  0.2  -1.1  -2.9* -0.6  -0.6  -0.3   0.1   0.1 | -1.7* -1.5* -0.2
      MCKP           +3.1  +0.6  +1.5  -0.7  -2.5* -0.2  +0.3  -0.2  -0.3  -0.3 | +1.8* -1.1  -0.1
      NSGA3-500      -5.5* -3.0* -3.7* -3.0* -2.1* -3.0* -1.5* -1.1  -0.3  -0.3 | -4.0* -2.7* -0.8*
    OUR METHOD DOES NOT BEAT THE GRID BASELINE per band: Llama wins 4.17 (+6.6) and 4.89 (+2.3),
    loses 4.35 (-3.6), band means n.s.; Qwen loses significantly in the low (-1.7) and mid (-1.5)
    bands. The headroom is real where the proxy misranks: on Qwen's low band MCKP beats the grid
    (+1.8*) with configs the proxy rates 12-16 % worse (111/112). The mean-over-budgets summaries in
    107/116 hid these per-band losses. (Grid, NSGA3 and MCKP all remain baselines.)

116. THE W/KV CORRECTION DOES NOT GENERALISE -> NO-GO ON THE ROTATED POOL FOR NOW. (2026-09-28.)
    beta-2.2 picks, seed-0 RULER (8/10 budgets): 68.4 76.6 81.5 87.5 88.4 88.5 89.8 90.3 vs grid
    66.3 76.6 81.6 86.5 89.4 89.9 90.5 90.7 -> corrected - grid -0.06 [-0.68, +0.53], - MCKP -0.30
    [-1.04, +0.42]. It gains where the probe was (4.03 +2.1, 4.57 +1.0) and loses above it (4.75
    -1.0, 4.93 -1.4): the "more W wins" price is a low-band effect, a global correction trades it
    away elsewhere. (It was a diagnostic; the user rightly flagged it as a heuristic.) Gate result:
    the objective's mispricing does not cost measurable accuracy over the whole budget range, so
    the 75 GPU-h rotated Qwen pool is not justified now.
    STATE OF PLAY (both models, RULER@16K, paired CIs): every structured arm -- pipeline, anchor
    grid, elite search, MCKP (Qwen) -- beats the matched NSGA3-500 (Llama +5.9..+6.4, Qwen +1.3..
    +2.5); among them the differences are within noise (Llama 80.3-80.8, Qwen 84.3-85.5).

115. A ONE-PARAMETER W/KV PRICE CORRECTION FOR QWEN (fit on seed-1, test on seed-0). (2026-09-27.)
    score = log smargin - beta * wbits; beta chosen by mean in-box Kendall tau against the SEED-1
    RULER labels of the 24-config probe: beta 0 -> tau 0.19, 1.0 -> 0.38, 2.0 -> 0.55, 2.2 -> 0.57
    (best), 3.0 -> 0.57. Applied to the union of every measured Qwen config (grid U MCKP front U
    grid-seeded stage 2 U elite search; 5,352 configs; loss column replaced by exp(score)),
    picked per budget by post_search (budget_as_cap), RULER on SEED-0 prompts (disjoint from the
    fit): pool save/awq_table/Qwen2.5-7B-Instruct_wkv_corrected_beta2.2, 10 jobs. The honest test
    of "the objective, not the search, is the bottleneck on Qwen".

114. QWEN MATCHED BASELINES + THE PROBE IS NOT NOISE. (2026-09-27.)
    (a) Qwen RULER@16K, same budgets, all arms AWQ-table + rotation + smargin:
          pipeline 84.3 | elite 85.4 | anchor grid 85.3 | MCKP 85.5 | NSGA3-500 (26k evals) 83.0
        paired vs NSGA3-500: grid +2.34 [+1.72, +2.94], elite +2.44 [+1.85, +3.05], MCKP +2.48
        [+1.89, +3.07], pipeline +1.29 [+0.71, +1.87]. Every structured arm beats NSGA3 on Qwen too.
    (b) Seed-1 RULER labels (different prompts) on the probe (19/24 so far): spearman with seed 0
        0.98 overall, within-budget tau 0.62-0.73; tau(wbits, RULER) 0.87 / 0.81 / 0.73 at 4.03 /
        4.21 / 4.39 GiB on BOTH seeds. The rotated-Qwen "more W wins" effect is real, not label noise.
    NEXT: a one-parameter W/KV price correction of the objective, score = log smargin - beta *
    wbits, beta fitted on the SEED-1 labels only (in-box tau), then re-pick every budget from the
    union archive (grid U MCKP U elite U stage 2) and score on seed-0 RULER (disjoint prompts).

113. ON THE ROTATED QWEN PROBE, "MORE W BITS" ORDERS RULER BETTER THAN ANY PROXY. (2026-09-27;
    same 24 configs as 112, 10 proxies measured on each.) In-box Kendall tau vs RULER per budget
    (4.03 / 4.21 / 4.39 GiB) and the RULER of each proxy's pick (best 69.6 / 77.8 / 83.6):
      gov smargin pp512_s128 (current)   0.00 0.50 0.14   picks 64.1 76.9 81.4
      gov smargin pp128_s32 n32          0.14 0.50 0.36         65.4 76.4 81.4
      gov margin / JSD / wt2 margin      0.00-0.07 / 0.29-0.50 / 0.07-0.36   ~64 / ~77 / ~81.5
      needle_jsd_pp128_s32 (RULER text)  0.14 0.21 0.36         68.1 76.9 83.6   <- best proxy
      needle_nll                        -0.57 -0.43 -0.36       62.9 73.7 77.9   (anti)
      -wbits (max W bits in budget)      0.43 0.57 0.71         68.1 76.6 83.6
    The unrotated Qwen pool said the opposite (in-box tau wbits -0.49, eff_kv +0.71, finding 1):
    ROTATION FLIPS QWEN's W/KV PRICE -- rotated KV quantisation barely hurts RULER retrieval, while
    every teacher-distance proxy still charges it. 8 configs per budget and seed-0 labels (the same
    prompts as the evaluation), so: RULER seed-1 labels for the same 24 (1017838.., m_rot_s1) to
    check label stability before re-selecting Qwen's objective on a rotated labelled set.

112. QWEN LOW-BUDGET W/KV PROBE: RULER WANTS MORE W, EVERY PROXY WANTS MORE KV. (2026-09-27; 24
    configs at 4.03 / 4.21 / 4.39 GiB spanning the W/KV split, incl. the grid and MCKP picks, KV
    rotation on, RULER@16K + 4 proxies; pool save/awq_table/2609271630_Qwen..._wkvprobe.)
      4.39 GiB:  W 2.58/KV 4.07 -> RULER 75.3 ... W 2.95/KV 2.22 -> 83.6 (monotone in W);
                 smargin prefers W 2.84/KV 3.77 (0.718, RULER 81.4) and rates the RULER-best
                 0.812 (13 % worse).
      4.03 GiB:  RULER-best W 2.38/KV 3.10 (69.6, the MCKP pick); all proxies pick W 2.44/KV 2.58
                 (64.1).
    In-box Kendall tau (8 configs/budget, noisy): smargin pp512_s128 0.00 / 0.50 / 0.14;
    smargin pp128_s32 0.07 / 0.50 / 0.29; JSD pp512_s128 0.00 / 0.29 / 0.07; margin 0.07 / 0.50 /
    0.29. Every proxy picks 1.0-5.5 pts below the probe's best. None fixes it: the gov_report
    teacher-distance family over-prices KV damage relative to RULER on Qwen WITH rotation
    (rotation helps RULER retrieval +7.5 on Qwen, 66, more than it lowers the gov distance).
    The Qwen proxy protocol was chosen on an UNROTATED pool.
    NEXT: needle (RULER-generator) and other protocols measured on the same 24 configs
    (1017814-837); if none orders them, the per-model proxy must be re-selected on a ROTATED pool.

111. THE BOTTLENECK HAS MOVED FROM THE SEARCH TO THE PROXY. (2026-09-27.)
    (a) Mutation-only ablation (109), vs the shared 500-config DOE, per budget: Llama iter 60
        knowledge -0.74 % (2 budgets improved) / level-switch -0.53 % (3); Qwen 0.00 % (0) /
        -0.34 % (3). Swapping the mutation alone does not fix the NSGA stage 2 -- its weakness is
        the selection / candidate choice, not the operator. Runs stopped at iter 60, no RULER.
    (b) More search does not move RULER: elite search +10 curiosity rounds (1,600 evals total,
        proxy gains held-out-verified, 106): Llama 80.4 (vs grid +0.14 [-0.46, +0.69]), Qwen 85.1
        (-0.17 [-0.61, +0.31]). Grid U MCKP-front, picked by the proxy: Llama +0.06 [-0.27, +0.40];
        Qwen identical to the grid.
    (c) Why Qwen grid U MCKP == grid: the proxy rates MCKP's low-budget picks 12-16 % WORSE than
        the grid's (4.03 GiB 1.360 vs 1.212; 4.39 GiB 0.855 vs 0.739) although they score MORE on
        RULER (69.4 vs 66.3; 83.1 vs 81.6). MCKP's picks spend more on W, less on V -- the proxy's
        W/KV exchange rate is off on Qwen at low budgets (cf. 59: proxies over-weight K/V).
        The Qwen protocol (gov pp512_s128) was chosen on the UNROTATED pool; the pipeline runs
        with rotation.
    => Further search effort cannot beat the grid on RULER while the proxy mis-prices W vs KV in
       the band with the headroom. NEXT: a low-budget W/KV-split probe on Qwen with rotation --
       ~6 configs per budget at 4.03 / 4.21 spanning the split (from grid U MCKP U elite
       archives), RULER on each, then compare candidate proxies' ordering on exactly those
       configs (smargin pp512_s128 vs pp128_s32 vs JSD, measured on the same configs).

110. SEARCH METHODS FROM RELATED AREAS FOR STAGE-2 EXPLOITATION (2026-09-27, user).
    Matched to what we measured: near-additive axes, exact additive memory, a weak global
    recombination (105), strong local moves (106), model-dependent W/KV interaction (93/104).
    * Trust-region BO for high-dim / categorical spaces -- TuRBO; CASMOPOLITAN (ICML'21, Hamming-
      ball TR around the incumbent, expands on success / shrinks on failure); MORBO (UAI'22,
      several TRs in parallel, centres = Pareto points with the largest hypervolume
      contribution, budget-agnostic front coverage). = the principled form of our elite search:
      add ADAPTIVE move radius per elite and HV-contribution centres instead of fixed cells.
    * Local search / hill climbing (White et al. 2020: "local search is state of the art" on NAS
      benchmarks; fails on very large spaces) and EvoPress (level-switch + multi-step selection)
      -- being tested as a mutation-only ablation (109); multi-step screening simulated (103).
    * Regularized evolution (REA, Real et al.; tournament + aging) -- the selection-component
      ablation after the mutation one.
    * Exact relaxations: ILP / MCKP / Lagrangian (HAWQ-v3, rate-distortion KV allocation) --
      exact under additivity, fails where W x KV interact (Llama, 93) but wins where they do not
      (Qwen low budgets, 104). Cheapest use: SEED the local search with the measured MCKP front,
      so exploitation starts from the best of both. First step launched: grid U MCKP measured
      front, picked per budget (Llama 620 / Qwen 477 measured configs; RULER just submitted).
    * EDA / cross-entropy (UMDA / PBIL: per-gene distributions of good configs) -- natural for a
      near-additive space; our KnowledgeMutation's 1st-stage value draws are EDA-like already.
    * Not recommended here: RL (HAQ) -- sample-hungry; differentiable bit relaxation -- needs
      gradients through fake-quant + ThinK + the AWQ table; CMA-ES -- continuous.

109. MUTATION-ONLY ABLATION OF THE NSGA STAGE 2 (2026-09-27, user: "did you just test changing
    crossover or mutation in the NSGA-based stage 2?" -- no: the elite search changed moves,
    selection, candidate choice and seeding at once, so its gain is not attributable). Now:
    same NSGA3 stage 2, same grid-seeded DOE, same crossover (AxisBlockCrossover), same RBF,
    ONLY the mutation swapped: KnowledgeMutation (per-gene base 0.06 x lever weight, 1st-stage
    value draws, module transplants -- ~20 genes/individual) -> LevelSwitchMutation
    (utils/second_stage.py; 1-2 EvoPress level-switches in one genome row, quality-ordered ranks,
    + 20 % one-step drift; unit test on 60 grid configs: 2.7 genes changed, |d wbits| 0.0003,
    |d eff_kv| 0.0008). second_search.py --mutation levelswitch, launcher MUTATION=, SAVE tag
    _mutlevelswitch (+ _seed<doe dir>). Jobs 1016477 (Llama) / 1016478 (Qwen), vs the
    knowledge-mutation runs 1016002 / 1016003 at matched iterations (proxy per cell / budget,
    then RULER). Next ablation if mutation matters: crossover off / rate.

108. MATCHED BASELINES ON LLAMA: OUR PIPELINE BEATS NSGA3-500 AND MCKP BY ~6.4 RULER PTS.
    (2026-09-27; all arms AWQ-table scored, KV rotation, smargin 8 docs, same search space, same
    10 budgets, RULER@16K, seed 0. NSGA3-500 = 26,000 evals (1012686, 21 h on 4 A100); MCKP =
    2,881 evals; pipeline = stage 1 (JSD W / margin KV, re-scored smargin) + stage 2 smargin.)
      GiB           4.17  4.35  4.53  4.71  4.89  5.07  5.24  5.42  5.60  5.78 | mean
      pipeline      43.9  58.2  75.2  82.3  88.5  90.0  91.3  92.7  92.4  93.3 | 80.8
      elite search  39.3  63.0  75.2  82.3  85.3  90.1  91.3  91.6  93.5  93.3 | 80.5
      anchor grid   37.3  61.8  75.2  83.1  86.2  90.0  91.3  91.6  93.2  93.3 | 80.3
      NSGA3-500     19.6  49.3  70.5  71.3  78.5  89.6  89.6  90.4  92.5  92.4 | 74.4
      MCKP          16.3  45.7  67.6  80.2  85.4  87.0  88.4  90.1  91.8  91.7 | 74.4
    Paired per-sample bootstrap (95 % CI): pipeline - NSGA3-500 +6.43 [+5.74, +7.13];
    elite - NSGA3-500 +6.13 [+5.42, +6.86]; grid - NSGA3-500 +5.94 [+5.22, +6.68];
    pipeline - MCKP +6.37 [+5.62, +7.12]. With 9x fewer evaluations than NSGA3-500.
    NSGA3 loses the low / mid band (4.17-4.89: -24 / -9 / -5 / -11 / -10) by starving W (2.36 bits
    at 4.17 vs 2.45) and spreading KV; MCKP by starving KV (93). The stage-1 decomposition +
    smargin is what wins; among the stage-2 variants (pipeline / elite / grid) the differences are
    within noise (107).

107. ON RULER, EVERY STAGE-2 VARIANT IS WITHIN NOISE OF THE GRID; WHY, AND WHAT IT WOULD TAKE.
    (2026-09-27; paired per-sample bootstrap over the 10 budgets x 650 samples, same prompts.)
      Llama  elite search - grid          +0.19 pts  95% CI [-0.32, +0.69]
             pipeline (smargin s1) - grid +0.49      [-0.10, +1.04]
             pipeline (original)   - grid +0.34      [-0.25, +0.90]
      Qwen   elite search - grid          +0.11      [-0.25, +0.48]
             pipeline - grid              -1.05      [-1.56, -0.56]   <- significantly worse
    RULER means: elite Llama 80.5 / Qwen 85.4 (grid 80.3 / 85.3, MCKP 74.4 / 85.5).
    Why the held-out-verified proxy gains (106) do not show: (a) at the BUDGET PICKS the elite
    search moved the proxy little (Llama 4.17: 1.407 vs grid 1.431, -1.7 %; 4.35: -4.1 %; many
    budgets picked the same grid config), its gains are spread over the 100 plane cells; (b) the
    in-box exchange rate is only ~0.3-1.1 RULER pts per 1 % smargin (pool slope: Llama 0.49 /
    1.12 / 0.80 / 0.41 pts for <4.3 / 4.3-4.6 / 4.6-5.0 / >5.0 GiB; Qwen 0.81 / 0.55 / 0.29 /
    0.26), so a significant +1 pt needs ~2-4 % proxy gains AT EVERY PICK, most in the low band;
    (c) near-ties: at equal proxy the picks differ by up to 4.6 RULER pts (Llama 4.17: 1.4066 vs
    1.4051 -> 39.3 vs 43.9), i.e. RULER sample noise (~2 pts paired per budget) dominates.
    NEXT: continue the elite search with CURIOSITY allocation (measurements go to cells that keep
    improving, 10 rounds x 100; jobs 1016190 / 1016191) to push the proxy further where it moves;
    then RULER. A claim of "beats the grid" needs a CI excluding 0 on this paired test.

106. ELITE LOCAL SEARCH FINDS REAL (HELD-OUT) IMPROVEMENTS THE NSGA2 STAGE 2 DID NOT.
    (2026-09-27; elite search 1016122 / 1016123, 6 rounds x 100 evals, seeded with the 3,500-config
    grid-seeded stage-2 archive.) Elites improved per round: Llama 45 38 42 41 30 43, Qwen 48 45
    39 34 35 31 of 100 cells (not converged); mean elite change -2.7 % (both), top-20 cells -6.2 %
    (Llama) / -5.5 % (Qwen) -- vs the NSGA2 stage 2 improving on the grid at 2/10 and 1/10 budgets
    in 3,000 evals (105).
    HELD-OUT check (documents 8-15, never used; old vs new elite of the 20 most-improved cells):
      Llama  search docs -6.2 %  held-out -5.9 %  better in 17/20, Wilcoxon p 0.001, corr +0.69
      Qwen   search docs -5.5 %  held-out -4.2 %  better in 20/20, Wilcoxon p <0.001, corr +0.35
    The gains are not document over-fitting (contrast the 4-doc objective, 84). Grid-seeded
    NSGA2 stage 2 RULER: Llama 80.5 / Qwen 85.5 (= grid 80.3 / 85.3, same picks mostly).
    Elite-search RULER pending: 1016157-166 (Llama), 1016167-176 (Qwen).

105. EVEN SEEDED WITH THE GRID, THE NSGA2 STAGE 2 RARELY IMPROVES ON IT; ELITE LOCAL SEARCH NEXT.
    (2026-09-27; grid-seeded stage 2 1016002 / 1016003, both auto-stopped at iter 60 with 20-iter
    front gain 0.2 %.) Per budget, best measured smargin among the 3,000 stage-2 configs vs among
    the grid seeds (negative = stage 2 better):
      Llama  4.17 -2.3 %  4.35 +1.9  4.53 +0.4  4.71 +3.3  4.89 -5.1  5.07 +6.1  5.24 +4.4
             5.42 +2.5  5.60 +0.4  5.78 +8.4      -> better at 2/10 budgets
      Qwen   4.03 -0.3 %, every other budget +0.5..+7.1 %          -> better at 1/10
    3,000 evaluations of recombination offspring found almost nothing better than the whole-
    config elites they started from (the user's point: the stage-2 algorithm itself is weak).
    RULER of these runs: 1016099-108 (Qwen), 1016111-120 (Llama).
    NEXT (tests/elite_search.py, awq_table.sh mode elite): MAP-Elites over the (wbits, eff_kv)
    plane (budget-agnostic), RBF surrogate kept, offspring = SMALL moves around each cell's elite
    (EvoPress-style level-switch within W or within K/V -- comp preserved; one-step drift to a
    neighbour cell; W-of-this + KV-of-neighbour cross); the RBF picks the best of 40 offspring per
    cell to measure; 6 rounds. Seeded with the 3,500-config stage-2 archive (grid included).
    Jobs 1016122 (Llama) / 1016123 (Qwen).

104. ON QWEN, MCKP >= ANCHOR GRID > STAGE-2 PIPELINE. (2026-09-27; RULER@16K, smargin pp512_s128,
    AWQ table + rotation; MCKP measured 16x16 front, 2,553 evals, RULER 1016012-021.)
      QWEN GiB     4.03  4.21  4.39  4.57  4.75  4.93  5.11  5.30  5.48  5.66 | mean
      pipeline     64.4  73.1  81.8  85.5  86.4  89.3  89.9  90.4  90.9  90.9 | 84.3
      anchor grid  66.3  76.6  81.6  86.5  89.4  89.9  90.5  90.7  90.8  90.8 | 85.3
      MCKP         69.4  77.2  83.1  85.8  86.8  89.7  90.8  90.5  90.5  90.5 | 85.5
    Opposite of Llama (MCKP 74.4, collapsing at low budgets, 93): on Qwen the additive MCKP wins
    the low budgets (+5.0 / +4.1 over the pipeline at 4.03 / 4.21) by spending MORE on W (2.74 /
    2.97 bits vs 2.45 / 2.64) and less on V (2.39 / 2.50 vs 2.64 / 2.71). Qwen's W x KV
    interaction is weak enough for additivity; Llama's is not. The stage-2 pipeline is last on
    Qwen and loses most exactly where the W/KV price matters (low budgets). Grid-seeded stage 2
    (1016003) is the next reading; the question for stage 2 is its W/KV trade at low budgets.

103. RELATED WORK CHECK (2026-09-27, user) -- ideas and novelty.
    * EvoPress (Sieberling et al., arXiv 2410.14649, ICML'25): evolutionary per-layer compression
      with (i) a LEVEL-SWITCH mutation that keeps the budget fixed (one layer down, an equal-size
      one up) and (ii) MULTI-STEP SELECTION -- offspring scored on few calibration tokens first,
      survivors on more. Simulated (ii) on our 32-doc dumps (smargin, in-box windows): screening
      on 1 doc and scoring the top 50 % on all 8 gives the SAME pick in 100 % of windows
      (Llama and Qwen) at 62 % of the evaluation cost; top 30 %: 95 % / 81 % same pick at 43 %.
      Idea for the search cost (with the caveat that search candidates are nearer ties than a
      pool). (i) = the comp-preserving swap move planned for stage 2 (102(3)).
    * SAIL / MAP-Elites / MOME (quality-diversity; SAIL = surrogate-assisted illumination): an
      archive that keeps the best solution per niche fills every accessible niche. Our coverage
      reservation (102) is a surrogate-assisted QD step on the comp axis; using it to cure the
      Pareto-front truncation a saturating proxy causes in mixed-precision search is, as far as
      found, not done in quantization NAS.
    * KVTuner (Li et al., ICML'25, arXiv 2502.04420): layer-wise KV precision pairs, MOEA/D via
      Optuna, with INTRA-LAYER PARETO PRUNING of (K, V) pairs + inter-layer clustering to shrink
      the space. Idea: prune our 35 per-module KV options (bits x group x ThinK prune) to the
      per-layer Pareto-optimal ones before stage 2. KV only, no weights, no joint search.
    * KV Pareto (arXiv 2512.01953): SYSTEMS-level joint KV-cache quantisation (int2/4/8) +
      chunked prefill + 4-bit AWQ weights, Pareto over uniform configurations on long-context
      tasks -- i.e. an anchor-grid-like design over uniform settings. It makes the anchor grid a
      literature-grounded baseline; our pipeline must beat it (the user's target).
    * RDKV (2605.08317) / RateQuant (2605.06675): rate-distortion water-filling bit allocation
      for the KV cache (Lagrangian, additive distortion) = the MCKP family; our MCKP arm shows
      additive allocation collapses at low budgets once W and KV interact (93) -- a point in
      favour of a learned joint model.
    * "Displacement Is Not Direction" (2606.19558): KLD's correlation with downstream accuracy
      collapses near the baseline (rho ~0) because KLD measures the VOLUME of disagreement, not
      its direction. Supports smargin (erosion of the teacher's decision margin = direction,
      plus a quarter-weight widening term), findings 44/89.
    * AMQ (Lee et al., EMNLP'25, this group): weight-only AutoML with a quantization PROXY, a
      quality predictor and iterative search-and-update. actquant extends it to joint W + KV
      (KIVI + ThinK + rotation), deploys the EXACT quantizer in search (AWQ table; HQQ as proxy
      misranks within budgets, 69-72) and a benchmark-aligned objective (smargin).
    DECISIONS: GO next -- (a) multi-step (1-doc screen -> 8-doc) evaluation in the searches,
    validated first on real search candidates; (b) comp-preserving swap moves in stage 2;
    (c) KVTuner-style per-layer Pareto pruning of the KV options, checked offline first.

102. PLAN FOR A BETTER STAGE 2 AND FOR STAGE-1 FLAT / COVERAGE (2026-09-27, user). Keep the RBF.
    STAGE 1 -- the precise truncation mechanism: on a flat (or noise-flat) objective a
    higher-comp arch with no lower predicted loss is Pareto-DOMINATED by the lower-comp one, so the
    NSGA2 candidate front keeps only the low end of the flat range and the search never samples
    above it (eps-bands cannot help afterwards, 99). Two fixes:
      (a) objective resolution: smargin / JSD (done; flat left only on Llama KV, 100);
      (b) COVERAGE RESERVATION (search.py --cov_frac / --cov_bins, launcher COV_FRAC, SAVE tag
          _cov<f>): each round, cov_frac of the K candidates go to the cov_bins comp bins with the
          fewest archive members, each = best PREDICTED arch of a short NSGA2 CONSTRAINED to that
          bin (seeded with the nearest archive members). The surrogate still ranks; only where to
          look is forced. Test: Llama KV axis, smargin, cov 0.2 (job 1016008) vs the margin KV
          archive (front stopped at 2.86) and the JSD KV run (1015921).
    STAGE 2 (budget-agnostic, RBF): the failure is WHAT it samples (96), so
      (1) DOE = measured anchor grid (running, 1016002/003, after the --doe_results bug fix);
      (2) the same coverage reservation over the (wbits, eff_kvbits) plane: per round, the
          least-sampled cells get a cell-constrained surrogate search (not budget-targeted);
      (3) whole-axis SWAP moves: replace the W part (or the KV part) of a good arch by another
          stage-1 front config -- the pair moves the grid wins with -- next to the per-gene
          mutation that finds the recombination gains (Llama 4.17 GiB, 95).
    (2)-(3) are built after (1) is read, so each change is measured on its own.

101. THE CURRENT RBF SURROGATE PREDICTS BETTER THAN AN ADDITIVE MODEL ON THE W AXIS; ADDITIVITY
    IS FOR OPTIMISATION, NOT ACCURACY. (2026-09-27, user challenge; scratchpad surr_cmp.py.)
    Replaying the real stage-1 trajectories: train on the first N archive entries, predict the
    next 500 the search measured (its own candidates); rho / within-comp-bin rho / RMSE(log):
                        N      cubic RBF (current)       additive ridge
      Llama W (JSD)    500   0.989 / 0.821 / 0.154     0.952 / 0.476 / 0.248
                      1500   0.999 / 0.970 / 0.037     0.997 / 0.927 / 0.063
                      3000   1.000 / 0.994 / 0.022     0.999 / 0.982 / 0.042
      Llama KV (margin) 500  0.960 / 0.592 / 0.082     0.972 / 0.712 / 0.063
                      1500   0.998 / 0.939 / 0.024     0.999 / 0.960 / 0.020
      Qwen W (JSD)     500   0.994 / 0.905 / 0.154     0.957 / 0.521 / 0.273
                      3000   1.000 / 0.995 / 0.012     0.999 / 0.968 / 0.054
      Qwen KV (margin)  500  0.946 / 0.369 / 0.131     0.956 / 0.512 / 0.157
                      2887   0.999 / 0.967 / 0.015     0.999 / 0.961 / 0.017
    (98's R2 0.997+ was a random split of a front-concentrated archive -- in-distribution; on the
    search's own next candidates the additive model is clearly worse on W, comparable on KV.)
    DECISIONS: keep the RBF in stage 1; cancelled the additive-DP stage-1 runs (1015987/988) and
    the W-in-FP16 KV run (user: not needed). Stage-1 coverage is fixed at the source (smargin /
    JSD objectives, 100), not by a different surrogate. In the decomposed stage 2 (98) the
    additive form is what makes EXACT per-axis optimisation (DP over 3^224 allocations)
    possible; its accuracy there (fitted on the full archives, the N=3000 regime: within-bin rho
    0.98 W / 0.91-0.96 KV) is close to the RBF's. If DBS under-performs, next step = hybrid:
    DP on the additive model to GENERATE per-axis candidates, the RBF to RANK them before
    measuring.
    UPDATE (user: "why are you still holding the additive model?"): DBS runs cancelled too. The
    stage-2 fixes that matter (96) are about WHAT the search samples -- the grid's whole-config
    pairs incl. high KV, spread over the whole plane -- not the surrogate; they go into the RBF
    stage 2 as its DOE. BUG found on the way: second_search.sh passed --doe_results only in the
    awq-POOL branch, so awq_table runs silently dropped the warm start (1015919/920 ran a fresh
    DOE; 0 of 1,000 archive entries came from the grid). Fixed; relaunched 1016002 / 1016003.

100. STAGE-1 FLAT / COVERAGE: WHAT smargin FIXED, WHAT REMAINS, AND A COVERAGE-GUARANTEED
    STAGE 1. (2026-09-27.) In the re-scored archives, Spearman(bits, loss) in the saturated range:
      W above 3.3 bits: smargin -0.97 (Llama) / -0.99 (Qwen)   [margin was +0.94 vs RULER, 87]
      KV above 2.5 eff: smargin -0.97 (Qwen) / -0.59 (Llama)   [margin -0.94 / -0.18]
    Best smargin per 0.25-bit bin falls monotonically everywhere EXCEPT Llama KV (0.308 0.306 0.306
    0.309 0.309 0.310 0.305 from 2.5 to 4.25), where RULER is also flat (V>=2.5 bought nothing,
    91) -- probably a real insensitivity, but the margin-searched archive holds only 1-18 configs
    per bin above 3 bits, so it is not established.
    Tests launched (Llama, smargin, 1 L40S each):
      (1) ADDITIVE-DP STAGE 1 (tests/dp_stage1.py): DOE 300 spread over the full comp range + 3
          rounds x 100 configs from the monotone-projected additive model's DP curve, evenly
          spaced in comp -- coverage guaranteed by construction, 600 evals vs 7,834 (NSGA W) /
          3,022 (NSGA KV). W axis 1015987, KV axis 1015988. Compare: measured best-per-bin vs the
          NSGA fronts (re-scored).
      (2) Is the Llama KV flatness the 4-bit-W floor? Same KV run with W in FP16 (1015989).
      (3) KV axis NSGA on JSD (1015921) for the JSD view of the same question.

99. A RELATIVE eps-BAND DOES NOT FIX THE FLAT / COVERAGE PROBLEM. (2026-09-27, user question;
    offline on the truncated margin archives.) Members beyond the front's end enter the band only
    through np.interp's extrapolation of the last front value:
      archive (front end)          eps 0.05  0.10  0.20  0.30   archive total above the end
      Llama W 4-doc  (3.41)            12    41   118   188    495
      Llama W 8-doc  (3.39)            42   115   198   264    564
      Llama KV       (2.86 eff)        36    67   133   166    205
    (a) Coverage is bounded by what stage 1 SAMPLED there -- a flat objective gives the search
        no reason to go there (W: 564 of ~7,400 archs above 3.4 bits; KV: 205 above 2.9).
    (b) The band cannot ORDER what it admits: inside the eps-0.2 band above the end,
        Spearman(bits, loss) = +0.03 / +0.17 (W) and +0.52 (KV) -- more bits look no better or
        WORSE, so stage 2 still prefers the low-bit members (the inverted margin of 87).
    (c) It dilutes the pool where it matters: 53-77 % of the band sits in the lower-comp half,
        where a relative eps of a large loss admits many poor blocks.
    (d) In practice eps 0.05 was on in every run: the 4-doc pipeline's picks still capped at 3.46
        W bits (83), and the original stage 2 put only 5.4 % of its evals above 3 eff KV bits (96).
    => the root cause is the objective's resolution in the saturated region, fixed at the source
       (JSD / smargin, 87/89) plus a monotone prior (DBS projection, 98). A coverage-only
       band-aid, if needed: comp-STRATIFIED bands (top-k per comp bin) instead of a relative eps.

98. A PRINCIPLED, BUDGET-AGNOSTIC STAGE 2: DECOMPOSED SEARCH (DBS). (2026-09-27, user: the current
    stage 2 is a naive search; stage 2 must NOT target the evaluation budgets.) tests/dbs_search.py.
    Structure it exploits, all measured: memory is exactly additive per module (0-byte error);
    each axis is near-additive -- ridge on per-module option indicators fitted on the stage-1
    archive predicts log smargin with held-out R2 0.997-1.000 and within-comp-bin rank rho
    0.95-0.98 (Llama/Qwen x W/KV); the W x KV interaction is low-dimensional but must be learned.
      1 per-axis surrogates f_W, f_KV (log smargin), projected MONOTONE (a better option never
        predicts more loss than one it dominates: bits up, group size down, pruning down) -- the
        raw fit inherits the stage-1 saturation and its DP curve stopped at 3.92 W / 3.67 KV bits;
        projected, the curves span 2.28-4.25 / 1.25-4.13.
      2 per-axis DP (MCKP, 1 MiB resolution) -> optimal allocation at every level (Llama 1,453 W x
        331 KV curve points): configs the stage-1 search never visited, unlike grid / pair search.
      3 joint link log L = quadratic(log f_W, log f_KV) on measured joint configs (seed: anchor
        grid), refitted every round (r 0.998 on the seed).
      4 budget-agnostic acquisition over the (wbits, eff_kvbits) plane (context-length-agnostic,
        like stage 2): 10 x 10 equal cells over the full range, best-predicted unmeasured product
        point per cell, 3 rounds (~300 evals).
      5 archive -> post_search selection per budget afterwards, like every other arm.
    vs MCKP: the per-axis models are fitted on thousands of real configs at all bit levels (not
    1-module marginals at the 4-bit reference), and the cross-axis interaction is learned (MCKP
    assumes additivity across axes -- its low-budget collapse, 93). Jobs 1015975 (Llama) / 1015976
    (Qwen), RULER auto-launched after. The budget-targeted pair search (97) stays a diagnostic only.

97. A STAGE 2 THAT SEARCHES THE JOINT CONFIGS OF THE STAGE-1 RESULTS (PAIR SEARCH), AND A
    BETTER STAGE-2 DOE. (2026-09-27, user.) tests/pair_search.py: universe = every (W_i, KV_j)
    pair of WHOLE stage-1 configs (Llama 5,015 x 2,158 = 10.8M pairs, smargin-rescored archives);
    memory is exactly additive (weight part + cache part, verified to 0 bytes), so every pair's
    deployment budget is known; surrogate = ridge on (log L_W, log L_KV, product, squares, wbits,
    eff_kv, ...) fitted on measured pairs (seed = the measured anchor grid, 364 Llama / 221 Qwen);
    4 rounds x 10 budgets x top-5 predicted pairs in [0.98, 1.005] x budget, distinct W and KV per
    budget, measured on smargin; output archive = seed + all measured pairs -> post_search.
    Budget-targeted (selection is by memory, not by a (wbits, eff_kv) front) and a superset of the
    grid, so on the proxy it can only match or beat it. Jobs 1015957 (Llama) / 1015958 (Qwen).
    BETTER DOE for the per-layer stage 2 (user): seed it with (a) the anchor grid (coverage incl.
    high KV) + (b) the pair-search measured pairs (near-optimal whole configs per budget), so the
    per-layer search starts at the best whole-config pairs of every budget and only has to find
    recombination gains (the 4.17 GiB effect, 95). Grid-only seeding is running (1015919/920).

96. WHY STAGE 2 DOES NOT BEAT THE GRID: IT LOSES ON ITS OWN OBJECTIVE, FOR LACK OF HIGH-KV
    BLOCKS. (2026-09-27; scratchpad proxy_vs_ruler.py.) PURPOSE (user): the pipeline must beat the
    anchor grid -- find out why it does not.
    (a) It is a SEARCH failure, not over-fitting: re-measured on the same 8 docs, the stage-2
        pick is NOT lower in smargin than the grid pick at most budgets (Llama 5/10 and 6/10,
        mean +0.6 / -0.1 %; Qwen 2/10, mean +0.2 %), e.g. Llama 5.78 GiB 0.316 / 0.292 vs grid
        0.274, Qwen 4.75 GiB 0.506 vs 0.481 -- despite 70-130 stage-2 archs per budget box
        against the grid's 3-10.
    (b) The missing region is HIGH KV. Share of evaluations with eff KV > 3 bits: original Llama
        stage 2 5.4 % (max 3.63), smargin-s1 stage 2 21 %, Qwen stage 2 35 %; the grid 38-46 %.
        The grid's high-budget picks sit at KV ~3.7 (Llama 5.42: w3.39 k3.72 v3.72; 5.78: w3.82
        k3.62 v3.69); stage 2's at KV <= 3. Cause: the stage-2 KV block pool is the eps-band of
        the KV-axis stage-1 front, which is truncated at 2.86 eff bits (92); the grid takes its
        KV anchors from the whole archive.
    FIXES UNDER TEST: (1) stage 2 warm-started with the measured anchor grid as its DOE
        (Llama 364 = grid + dense low band, Qwen 221; jobs 1015919 / 1015920) -- the archive then
        contains the grid, so the pick can only improve on it (proxy), and the search can
        recombine high-KV blocks. (2) Llama KV-axis stage 1 on JSD (job 1015921), to give the KV
        pool full coverage as JSD did for W (87); then stage 2 on it.

95. A DENSER GRID DOES NOT CLOSE THE 4.17 GiB GAP; STAGE 2's EDGE THERE IS COMBINATORIAL, AND
    THE PROXY SEES IT. (2026-09-27; low-band dense grid W 2.25-3.0 step 0.0625 x KV 1.25-2.5 step
    0.125 = 143 more measured combos, merged with the 221-grid; RULER 1015541-543.)
      GiB                      4.17  4.35  4.53
      pipeline JSD/margin s1   42.3  61.4  74.8    pick smargin 1.387
      pipeline smargin s1      43.9  58.2  75.2    pick smargin 1.405
      anchor grid 221          37.3  61.8  75.2    pick smargin 1.431
      grid 221 + dense 143     37.3  63.0  75.2    pick smargin 1.431 (same arch at 4.17)
    At 4.17 GiB the densified grid picks the SAME arch; stage 2's picks are 2-3 % lower on the
    proxy AND 5-7 RULER pts higher. Its gain is recombining per-layer W and KV blocks the grid
    (whole stage-1 configs only) cannot express, and it matters only where W/KV interact most.
    DESIGN: anchor grid for every budget + a joint stage-2 search confined to the lowest band
    (comp box around the lowest 1-2 budgets), seeded from the grid -- cheaper than a full stage 2.

94. CONFIRMED ON QWEN: THE ANCHOR GRID MATCHES OR BEATS STAGE 2; SWAPPING THE STAGE-1 OBJECTIVE
    TO smargin IS NEUTRAL. (2026-09-27; RULER@16K, real AWQ + rotation, seed 0.)
      LLAMA GiB              4.17  4.35  4.53  4.71  4.89  5.07  5.24  5.42  5.60  5.78 | mean
      pipeline, JSD/margin s1 42.3  61.4  74.8  83.7  86.7  88.3  91.1  93.2  92.1  92.9 | 80.6
      pipeline, smargin s1    43.9  58.2  75.2  82.3  88.5  90.0  91.3  92.7  92.4  93.3 | 80.8
      anchor grid             37.3  61.8  75.2  83.1  86.2  90.0  91.3  91.6  93.2  93.3 | 80.3
      MCKP (complete)         16.3  45.7  67.6  80.2  85.4  87.0  88.4  90.1  91.8  91.7 | 74.4
      QWEN GiB               4.03  4.21  4.39  4.57  4.75  4.93  5.11  5.30  5.48  5.66 | mean
      pipeline, smargin s1    64.4  73.1  81.8  85.5  86.4  89.3  89.9  90.4  90.9  90.9 | 84.3
      anchor grid             66.3  76.6  81.6  86.5  89.4  89.9  90.5  90.7  90.8  90.8 | 85.3
    (Qwen budgets: stage-2 archive min + Llama's headroom rule, 10 % trim; 5.48/5.66 exceed
    every config, so both arms pick the same max arch there.)
    (a) Re-scoring stage 1 under smargin (rank corr 0.997-0.999 with JSD/margin) changes the
        Llama pipeline by +0.2 on the mean -- neutral, as the rank correlations predicted.
    (b) On Qwen the anchor grid is AHEAD of stage 2 (+1.0 mean; +1.9 / +3.5 / +3.0 at 4.03 /
        4.21 / 4.75). Across both models the only budget where stage 2 clearly helps is Llama
        4.17 GiB (+5.0 / +6.6).
    DECISION (proposed): make the measured anchor grid the default second stage (221 evals,
    ~15 min, vs 3,500 evals ~2.4 h on 4 A100), and keep the joint search only as an optional
    refinement of the lowest-budget band, seeded from the grid. Qwen baselines launched for the
    full table: NSGA3-500 1015384 (A100 x4), MCKP measured front 1015385 (L40S x2).

93. STAGE 2 ADDS ALMOST NOTHING OVER A MEASURED ANCHOR GRID; MCKP LOSES AT LOW BUDGETS.
    (2026-09-27; Llama RULER@16K, same 10 budgets, real AWQ + rotation, seed 0; all arms scored
    on smargin 8 docs with the AWQ table. Anchor grid = 92(b), post_search 1014890-899; MCKP =
    measured 16x16 product front of the joint DP-MCKP (2,881 evals), 1014979-990.)
      GiB           4.17  4.35  4.53  4.71  4.89  5.07  5.24  5.42  5.60  5.78 | mean
      pipeline      42.3  61.4  74.8  83.7  86.7  88.3  91.1  93.2  92.1  92.9 | 80.6
      anchor grid   37.3  61.8  75.2  83.1  86.2  90.0  91.3  91.6  93.2  93.3 | 80.3
      MCKP          16.3  45.7  67.6  80.2  85.4  87.0  88.4  90.1  91.8   -   | 72.5 (9)
      4-doc margin  36.4  56.9  68.6  77.5  85.6  88.5  88.5  90.4  90.4  90.4 | 77.3
      NSGA3+rot*    14.9  52.6  65.4  83.7  87.9  89.7  89.6  91.7  91.5  92.2 | 75.9
      (* old NSGA3: HQQ-scored margin; the AWQ-table smargin NSGA3-500 is still running)
    (a) The anchor grid -- 17 W x 13 KV hand-picked stage-1 operating points, 221 measured
        combos, NO stage-2 search -- matches the full pipeline (80.3 vs 80.6). Stage 2 wins
        only at 4.17 GiB (+5.0; unsure-type failures 216 vs 268); elsewhere it is -0.4..+1.6 /
        -1.7 (5.07), inside the ~1.7-pt paired noise. Stage 2 costs 3,500 evals (~2.4 h on
        4 A100); the grid 221 (~15 min on 2 L40S): 16x cheaper for the same accuracy above 4.2 GiB.
        => the value is in STAGE 1 (per-axis search + quantizer + objective), and the
        joint search matters only in the lowest-budget band, where W/KV interaction is largest.
    (b) MCKP is far behind at low budgets (16.3 / 45.7 at 4.17 / 4.35): its additive model
        spends on W (2.70 bits at 4.17 vs 2.49) and starves KV, and the picks loop (170
        repetition failures of 650 at 4.17 vs 76). Additivity breaks exactly there (measured vs
        additive RMSE 0.17 on its front). From 4.71 GiB on it is within 1-3 pts.
    CAVEAT: one seed per arm; per-budget gaps below ~2 pts are noise.
    NEXT: Qwen anchor grid (jobs 1015223/224 -> RULER) to see whether (a) holds on Qwen; then
    consider replacing stage 2 by the anchor grid (optionally + stage 2 seeded from it, only
    for the low-budget band).

92. THE KV-AXIS STAGE-1 FRONT SATURATES TOO, AND AN ANCHOR-GRID BASELINE. (2026-09-26.)
    (a) The Llama KV-axis archive (2609241232, margin, W fixed at 4 bits) has NO front member
        between 2.86 and 4.1 eff KV bits: the best margin per 0.25-bit bin is flat from 2.5 to
        4.25 (0.255 0.248 0.251 0.253 0.260 0.264 0.261 0.272), and re-scored under smargin just as
        flat (0.305-0.310). Same failure as the W axis in 87, mirrored: the 4-bit-W damage floor
        hides KV gains above ~2.8 bits. Stage 2 still sees such blocks through its 5 % band, but
        the front does not span them. Candidate fix (not yet run): KV axis on JSD, as for W (87).
        Possibly related: the 4.89/5.07 GiB picks sit at eff KV ~2.9-3.2 and lose only on cwe (91).
    (b) ANCHOR-GRID BASELINE (user): the pipeline WITHOUT the stage-2 joint search. Per level,
        the lowest-smargin stage-1 archive member within half a step (W 2.25..4.25 step 0.125,
        17 anchors; KV 1.25..4.25 step 0.25, 13 anchors; front ends = uniform configs), all
        17 x 13 = 221 joint combos MEASURED on smargin (tests/anchor_grid.py +
        tests/rescore_archive.py --axis joint, jobs 1014858/859), picked per budget by measured
        loss (post_search --second_expr, budget_as_cap), RULER@16K on the same 10 budgets.
        Question it answers: how much does stage 2 add over hand-picked per-axis operating points?

91. V = 2 BITS IS NOT THE PROBLEM; THE 4.89/5.07 GAP TO NSGA3 IS ONE TASK (cwe). (2026-09-26;
    paired RULER@16K in the correlation harness, jobs 1011455-458, pool
    save/awq_table/2609261000_*_vrepick; scratchpad vrepick.py.) PURPOSE: 90(d) -- is the V=2.00
    habit of the smargin picks a proxy blind spot costing accuracy?
      budget  arch                    w/k/v bits      V prune  smargin   RULER   cwe
      4.89    pick                    3.22/2.91/2.00   29.0    0.569     87.0    34
      4.89    best with V >= 2.5      3.08/3.28/2.59   13.5    0.610     86.2    31
      5.07    pick                    3.45/3.12/2.00   37.0    0.487     88.1    37
      5.07    best with V >= 2.5      3.28/3.25/2.59   14.5    0.515     87.9    30
    (the harness reproduces post_search: 87.0 vs 86.7, 88.1 vs 88.3.) More V bits and less V
    pruning buy nothing (-0.8 / -0.2); the proxy's order was right. NO-GO on a V-aware objective.
    Per task vs NSGA3+rot, the whole deficit at these budgets is ruler_cwe (common-words
    extraction, n=50/task): 34 vs 44 at 4.89, 37 vs 62 at 5.07; every other task is within a
    few points or ahead. cwe is not explained by V bits, V pruning (alts above) or W bits
    (ours has MORE W at 5.07); it rises with W at fixed KV4 (87: 64 -> 79) and recovers at 5.24
    (61). Open, low priority: one task, n=50, KV-group-size / K-pruning are the remaining
    suspects.

90. THE smargin PIPELINE BEATS BOTH BASELINES: RULER MEAN 80.6 vs 77.3 (4-doc margin) vs 75.9
    (NSGA3+rot). (2026-09-26; post_search 1011245-1011257, RULER@16K, real AWQ + rotation, seed 0.
    Stage 1: W axis JSD 8 docs (2609251206, stopped at iter 150), KV axis margin 8 docs
    (2609241232 iter 200). Stage 2: smargin 8 docs, AWQ table, stopped at iter 60 (20-iter
    front gain 0.3 %). budget_as_cap. scratchpad cmp_smargin.py.)
      GiB           4.17  4.35  4.53  4.71  4.89  5.07  5.24  5.42  5.60  5.78 | mean
      smargin       42.3  61.4  74.8  83.7  86.7  88.3  91.1  93.2  92.1  92.9 | 80.6
      4-doc margin  36.4  56.9  68.6  77.5  85.6  88.5  88.5  90.4  90.4  90.4 | 77.3
      NSGA3+rot     14.9  52.6  65.4  83.7  87.9  89.7  89.6  91.7  91.5  92.2 | 75.9
    (a) Low budgets: +27.4 / +8.8 / +9.4 over NSGA3+rot, +5.9 / +4.5 / +6.2 over the 4-doc
        pipeline. Wrong answers that are "unsure" (no reference, low confidence) drop the most:
        4.17 GiB 216 vs 293 (4-doc) vs 259; 4.53 GiB 79 vs 103 vs 138. Degenerate repetition at
        4.17 is higher than the 4-doc pick (76 vs 44, mean 43.5 generated tokens) but half
        NSGA3's (155).
    (b) 4.71 GiB: the 4-doc pipeline's -6.2 hole is closed (83.7 = NSGA3). 4.89 / 5.07 are
        -1.2 / -1.4 vs NSGA3, inside the ~1.7-pt paired noise. 5.24-5.78: +1.5 / +1.5 / +0.6 /
        +0.7 over NSGA3 and +2.6 / +2.8 / +1.7 / +2.5 over the 4-doc pipeline.
    (c) COVERAGE FIXED: picks reach W 3.61 / 3.81 / 3.80 bits at 5.42-5.78 GiB (the 4-doc
        pipeline was capped at 3.46 by its truncated W front, 83-85/87).
    (d) ALLOCATION PATTERN: V bits sit at 2.00 in 8 of 10 picks while K rises to 2.9-3.3 and W
        takes the rest; NSGA3 spends 2.5-3.25 bits on V. The two budgets where we trail NSGA3
        (4.89 / 5.07) are V=2.00 picks. Open question: is V=2 the right price (59: the pool
        rewards K>V) or an artefact of the margin-scored KV front? Test: KV-axis stage 1 on
        smargin, or a V>=2.5 constrained re-pick at 4.89/5.07.
    CAVEATS: one seed (search-seed spread ~5 pts at single budgets); four things changed vs the
    4-doc pipeline at once (W objective JSD, 8 docs, stage-2 smargin, 60 it) -- the claim is the
    pipeline, not any one component. The gain is largest exactly where it was predicted (low
    budgets: allocation quality; high budgets: W coverage).
    DECISION: this is the new default Llama pipeline. Next: (1) replicate on Qwen with the same
    recipe (needs the Qwen AWQ table, ~1.4 GPU-h), (2) the V-bit question in (d).

89. WHY THE MARGIN LOSS LOSES THE W AXIS, AND A ONE-TERM FIX. (2026-09-26; per-token dumps
    gov_tok_pp128_s32_chat_n32 of 29 W-archive configs (KV4, rot; jobs 1009319-347), 7 with
    RULER (87); guard = the six in-box pool cells of 86; scratchpad wmargin_fix.py,
    proxy_sweep.py.) PURPOSE: the user asked to fix margin's W-bit coverage problem rather
    than drop margin for the W axis.
    (a) MECHANISM. Low-bit W configs WIDEN the teacher's top-2 gap (student over-confident on
        the teacher's pair): mean signed change m_student - m_teacher = +0.53 below 3.3 bits vs
        +0.27 above, rho vs W bits -0.95. relu(m_teacher - m_student) forgives widening, so a
        3.4-bit mix that sharpens looks as good as uniform 4-bit. The part of the loss from
        confident tokens (m_teacher >= 4, 24 % of it) even RISES with W bits (held-out rho +0.43).
        On top, the search's 8 docs add selection optimism where it sampled densely (3.4 bits):
        on those docs the archive's margin ranks W backwards (rho +0.71), on the 24 held-out
        docs merely weakly (-0.69).
    (b) FIX = charge the widening too:  smargin = relu(m_t - m_s) + 0.25 * relu(m_s - m_t).
                                  W order >=3.3  held-out  RULER(7)  in-box regret vs margin
                                  (search docs)  docs                (6 cells, held-out split)
          margin (current)            +0.71       -0.69    +0.21     0
          margin + 0.05 * widening    +0.30       -0.85    +0.07
          margin + 0.10 * widening    -0.91       -0.95    -0.75     -0.06 -0.07 +0.03 +0.02 -0.00 +0.03
          margin + 0.25 * widening    -0.99       -0.98    -0.89     -0.22 -0.09 +0.12 +0.03 +0.09 +0.01
          margin + 0.50 * widening    -0.98       -0.98    -0.89     -0.32 +0.26 +0.09 +0.06 +0.18 +0.08
          margin, both gaps capped 4  -0.95       -0.98    -0.89     +0.04 -0.12 -0.12 +0.27 +0.29 +0.15
          JSD                         -0.98       -0.99    -0.89     +0.22 +0.41 +0.10 +0.34 +0.59 +0.24
        (in-box cells: Llama s128, Llama s32 32 docs, Llama s32, Qwen s128, Qwen s32, Qwen pp512)
        0.25 matches JSD on the W axis and keeps margin's in-box W/KV selection (mean -0.01 pts
        vs margin; JSD +0.32). Two-sided |dm| is worse in-box (+0.43): widening must be charged
        LESS than erosion.
    CAVEATS: 29 configs selected by the old margin search (the search-doc column is biased
    against margin; the held-out column is the fair one); whether a search OPTIMISING smargin
    creates its own optimism is only known after one -- the held-out check stays mandatory.
    IMPLEMENTED: loss_func='smargin' (utils/loss.MarginLoss(sharpen=0.25)), registry
    gov_smargin_pp128_s32_chat (+_n32), SAVE tag _mgovs. GPU cross-check vs the dump: jobs
    1009417/418.

88. THE JSD W-AXIS SEARCH CONVERGES BY ITER ~100; STOP EARLY. (2026-09-26, offline on the
    archive of job 1000033, stopped by hand at iter 150 after 14.5 h on 2x L40S.) PURPOSE: the
    user flagged the W search as too slow; find what can be cut without losing front quality.
    (a) Front loss on a 20-point wbits grid, mean relative gain over the previous 20 iters:
        iter 30 20 %, 50 8.3 %, 70 3.8 %, 90 2.2 %, 100 1.8 %, 120 1.1 %, 150 0.5 %. At >= 3.0
        bits iter 80 is within 0-3 % of iter 150 -- below the ~8 % held-out document noise (84/85),
        so the last half of the iterations buys nothing that generalises (same as 78).
        IMPLEMENTED: search.py --early_stop_tol/--early_stop_window (single comp_obj; checked at
        each save_iter; all ranks break together), launcher default 0.02 / 20 -> stops at iter 100
        on this run = ~2x faster W axis. Also: search.sh forces QEFT off for awq_table (1000027
        crashed on it).
    (b) JSD is ADDITIVE over W modules: a ridge linear model on per-module 2/3-bit indicators
        predicts sqrt(JSD) with held-out R2 0.998 (0.971 and rho 0.995 at >= 3 bits; median
        error 2.2 %). But a one-shot fit is not a free replacement for the search: fitted on the
        400 random DOE archs it picks per-0.05-bit-bin archs 14-18 % worse than the best (the
        DOE never visits the front); fitted on 200 near-front archs, 5 %. => a DP/MCKP front
        from an additive model needs near-front data (search_mckp's measured marginals). Worth
        it for the next W axis (Qwen): ~450 evals instead of ~5000. Not needed now.
    Stage 2 launched on iter_150 (job 1009304, A100 x4).

87. ON THE W AXIS THE MARGIN LOSS RANKS BACKWARDS ABOVE 3.4 BITS; JSD TRACKS RULER.
    (2026-09-25; held-out jobs 999062 (KV4) / 999289 (KV FP16), RULER@16K jobs 999308-314 on
    7 configs of the 8-doc AWQ W archive 2609250712/iter_200, KV fixed at 4-bit gs128, rot.
    Pool: save/awq_table/2609251130_..._wfront_kv4.) PURPOSE: the W-axis stage-1 front stops at
    3.39 bits (83-85); is the region above it worthless (margin's view) or cut off by a
    blind objective (JSD's view)? Only RULER can say.
      wbits                   3.04   3.39   3.66   3.86   3.94   4.17   4.25(uniform 4)
      RULER@16K               87.3   89.8   91.9   91.1   91.2   92.1   92.8
      search margin (docs0-7) .324   .224   .228   .226   .232   .260   .272
      held-out margin, KV4    .403   .274   .246   .229   .240   .271   .274
      held-out margin, KV16   .401   .277   .239   .219   .232   .261   .270
      held-out JSD, KV4       .052   .031   .023   .018   .017   .010   .008
    Spearman(loss, RULER) over the 6 configs >= 3.3 bits (negative = right direction):
    search margin +0.94, held-out margin +0.43, held-out JSD -0.83.
    (a) RULER keeps rising with W bits at fixed KV4: +3.0 pts from 3.39 to 4.25 (task gains in
        cwe 64->79, vt 88->99, multikey_3 96->100). The truncated front costs real accuracy.
    (b) The margin loss is not just flat there, it points the wrong way: the search objective
        rates uniform 4-bit as 20 % WORSE than the 3.39-bit mix. Removing KV quantisation does
        not fix it (KV16 column), so it is not the KV4 floor -- margin itself loses the W signal
        once W damage is small (it watches the teacher's top-2 gap, which 4-bit W barely moves,
        while mixed allocations shift it in either direction by noise).
    (c) JSD orders all 29 held-out configs by W bits (rho -0.99 above 3.3) and agrees with RULER.
    (d) The margin's advantage (44) is an IN-BOX W/KV-trade result; on a pure W axis at high bits
        it has no resolution. Stage-2 margin selection may therefore under-weight W at high
        budgets too (82's 4.71+ GiB losses) -- to be checked on the stage-2 front.
    DECISION (go): W-axis stage 1 on gov_jsd_pp128_s32_chat (same 8 docs, AWQ table, rot,
    200 it, job 1000027, 2x L40S); stage 2 keeps margin, fed the JSD W archive (auto-launch).
    The margin-front stage 2 (998657, 35 min into DOE) was cancelled: its W pool is the
    deficient one.

86. NO PER-TOKEN VARIANT BEATS THE MARGIN LOSS ACROSS MODELS. (2026-09-25, offline, zero GPU;
    scratchpad proxy_sweep.py.) PURPOSE: is there a better search objective than
    mean relu(m_teacher - m_student)? 36 new variants on the per-token dumps (erosion power
    0.5/1/2, relative erosion, safety hinge relu(t - m_q), capped erosion, soft flip / soft
    flip gain, fork weighting, overshoot past the flip, margin x JSD, dCE, KL, top-5 TV,
    arch-level z-blends of margin with JSD / flip, per-document geometric mean). Knob
    chosen on half the archs, scored on the other half, 60 splits; pick regret minus the
    margin loss's, six cells (Llama s32 n8 / s32 n32 / s128, Qwen s32 / s128 / pp512 s128):
      margin^2 [doc geo-mean]    -0.07 -0.04 +0.08 -0.05 -0.15 +0.07   mean -0.03
      margin (current)            0     0     0     0     0     0
      margin x JSD                -0.10 -0.04 -0.22 +0.17 +0.54 +0.17   mean +0.09
      dCE                         -0.12 -0.14 +0.01 +0.23 +0.73 +0.27   mean +0.16
      JSD                         +0.22 +0.41 +0.10 +0.34 +0.59 +0.24   mean +0.32
      flip / soft flip / hinge    +0.4 to +0.6 mean;  overshoot relu(-m_q) +0.8
    Variants that win on Llama (margin x JSD, dCE, KL) lose on Qwen by more; the only
    consistent one (margin^2 geo) is within noise (-0.03 pts). With finding 38c (~36 older
    variants), ~70 token-level reweightings are now exhausted: the margin loss is the top of
    this family. DECISION: no-go on changing the token-level objective. What is left: which
    documents (74d), and the high-W-bit saturation (83-85) -- tested next with the W front
    re-measured on held-out docs under KV FP16 and under JSD (jobs 999062/999063).

85. EIGHT DOCUMENTS ARE NOT FITTED THE WAY FOUR ARE. (2026-09-25; job 998367, same held-out
    check as 84 on the 8-doc AWQ W archive 2609240335/iter_110, held-out docs 8-11,13-16 of the
    32-doc order; the 8-doc objective uses docs 0-7.)
                                  4-doc (84)    8-doc
      rho(search, held-out)         -0.04       +0.60
      rho(wbits, held-out)          -0.95       -0.65
      above 3.3 bits                -0.84       -0.00
      held-out loss of the search's best pick / uniform 4-bit   1.42   1.00
    With 8 documents the search objective still ranks archs like held-out text overall, and
    its best pick is as good as uniform 4-bit on unseen documents (not 1.4x worse). Above
    3.3 bits it has no resolution (rho ~0) but does not reverse. The best held-out config is
    a 3.86-bit mix (0.229), better than uniform 4-bit (0.274) -- mixed precision is real there.
    DECISION (go): drop the 4-doc objective for the search; use 8 documents. Resume the 8-doc
    AWQ W-axis stage 1 from iter 110 to 200 (4 GPUs), then joint stage 2 on 8 docs, 200 it,
    seed 0, with the held-out-document check on its front before benchmarking.

84. THE 4-DOCUMENT OBJECTIVE IS OVERFIT BY THE SEARCH: ON HELD-OUT DOCUMENTS THE W FRONT'S
    ORDER REVERSES. (2026-09-25; job 998360, tests/heldout_doc_check.py: 22 archs of the W-axis
    stage-1 archive 2609241945 -- the best 3 per 0.2-bit bin from 2.85 bits up, plus uniform
    4-bit -- re-measured with the same protocol/quantizer/rotation on 8 HELD-OUT gov_report
    documents [0 1 3 4 5 6 7 8] instead of the search's [12 2 29 27].)
      wbits      search loss (4 docs)   held-out loss (8 other docs)
      4.25 u4          0.224                  0.269
      3.9              0.207-0.212            0.25-0.27
      3.7              0.196                  0.288
      3.6              0.191-0.196            0.34-0.36
      3.4              0.184-0.187            0.38-0.40   <- the archive's "best"
      3.25             0.201-0.203            0.44
      3.0              0.255-0.258            0.53-0.54
      Spearman: wbits vs held-out -0.95 (monotone, as physics says); search vs held-out -0.04
      overall and -0.84 above 3.3 bits.
    (a) WHY THE FRONT STOPS AT 3.4 BITS: the stage-1 search spent ~5800 evaluations minimising
        a loss scored on 4 documents x 128 answer tokens = 512 tokens, and found configs that
        fit THOSE tokens. Its "best" 3.4-bit config is 2x worse than uniform 4-bit elsewhere.
        Above ~3.3 bits the search objective ranks configs almost exactly BACKWARDS.
    (b) WHY THE POOL ANALYSIS MISSED IT: 74(d)/76 validated the 4 documents held out over ARCHS
        of a random pool -- no optimisation pressure. Under search pressure the documents are
        the thing being fitted (optimizer's curse on the objective, 77, now measured directly).
        Held-out-over-archs is not held-out-over-documents; objectives must be validated on
        documents the search never saw, on SEARCHED archs.
    (c) CONSEQUENCES: the 4-doc pipeline's picks (82, 83) were chosen with an overfit
        objective; the high-budget losses and the truncated front follow from it. The +21.5
        at 4.17 GiB still stands on RULER, but its attribution to the objective is now doubtful.
        More stage-2 iterations on this objective would fit the 4 documents harder.
    DECISION: do not resume the 4-doc stage 2 to 200 iterations. The objective must use enough
    documents that the search cannot fit them (8 already truncated at 3.73; this check should
    be repeated on the 8-doc archive), and every future search gets a held-out-document check
    of its front before its picks are benchmarked.

83. WHY THE AWQ-SCORED ARCHIVE STOPS AT 5.22 GiB: THE STAGE-1 W FRONT SATURATES EARLIER UNDER
    THE 4-DOC OBJECTIVE. (2026-09-25, offline.) PURPOSE: 82(c) -- four budgets had no arch.
      stage-1 W archive range [2.25, 4.25] in both runs, but its Pareto FRONT spans
        4-doc AWQ (2609241945)   wbits [2.25, 3.41]
        8-doc HQQ (2609182124)   wbits [2.25, 3.73]
      stage-2 joint archive: new wbits <= 3.63, eff_kv <= 3.47; old wbits <= 3.92, eff_kv <= 4.24
    Above ~3.4 bits extra weight bits no longer lower the 4-doc loss by more than its noise,
    so higher-bit configs are dominated and never reach stage 2's pool; the budgets that need
    them (5.24-5.78 GiB, wbits ~3.6-4.1 in the NSGA3 picks) are then empty. Cost of the
    noisier objective (77) showing up as a truncated front. Little is at stake there (RULER
    saturates ~88-92), but a deployable search must fill every budget.
    FIX (opt-in, no re-search): post_search --budget_as_cap (BUDGET_AS_CAP=1): if the budget
    box is empty, pick the best measured arch UNDER the budget cap. Re-run for the 4 high
    budgets: 998042-998045. Open question it exposes: in the saturated region the proxy
    cannot say whether spending the remaining memory helps (NSGA3 gained +2-3 RULER there
    with wbits 3.6-4.1), so "cap" may leave accuracy on the table -- a stage-1 front that
    keeps near-dominated high-bit configs (wider epsilon at high bits) is the search-side fix.
    RESULT (998042-998045): 5.24 GiB -> the 5.07 pick again (5.09 GiB, 88.5); 5.42 / 5.60 /
    5.78 GiB -> the archive's top arch (5.39 GiB, wbits 3.63, eff_kv 3.47), 90.4 each. Full
    10-budget table vs NSGA3+rot (60):
      GiB    4.17  4.35  4.53  4.71  4.89  5.07  5.24  5.42  5.60  5.78 | mean
      new    36.4  56.9  68.6  77.5  85.6  88.5  88.5  90.4  90.4  90.4 | 77.3
      NSGA3  14.9  52.6  65.4  83.7  87.9  89.7  89.6  91.7  91.5  92.2 | 75.9
    The high budgets lose 1.1-1.8 each (inside the seed spread individually, but the same
    sign at all five): the new pipeline stops spending memory at 5.39 GiB because its
    front saturated. The low-budget gain (+21.5 at 4.17) dominates the mean (+1.4).

82. FIRST END-TO-END RESULT OF THE AWQ-SCORED TWO-STAGE SEARCH: +21 RULER AT THE LOWEST
    BUDGET, HALF THE RETRIEVAL FAILURES -- AND A COVERAGE GAP. (2026-09-25; Llama, RULER@16K,
    post_search 997267-997273 on the joint archive of 996823 = stage 2 50 it, 4-doc objective
    d4L, AWQ table, rotation on, seed 0; stage 1 2609241945 wbits / 2609242020 eff_kvbits,
    200 it each. Deployed with real AWQ + rotation. Baseline: NSGA3 (HQQ-scored, 8-doc
    gov_margin) picks evaluated WITH rotation, finding 60 -- the only rotated baseline.)
      budget GiB      4.17   4.35   4.53   4.71   4.89   5.07   | mean(6)
      new pipeline    36.4   56.9   68.6   77.5   85.6   88.5   |  68.9
      NSGA3 + rot     14.9   52.6   65.4   83.7   87.9   89.7   |  65.7
      delta          +21.5   +4.3   +3.2   -6.2   -2.3   -1.2   |  +3.2
    Generations (per-example dumps, same prompts): at 4.17 GiB degenerate loops 15.2 % ->
    3.5 %, no-answer (retrieval) failures 347 -> 169; at 4.35 / 4.53 no-answer 151 -> 106 /
    98 -> 62. At 4.71 the new pick is worse (41 vs 37 no-answer, more wrong-content).
    Allocation (same complexity code, both from the post_search logs): at 4.17 the totals
    match (wbits 2.45 vs 2.42, eff_kv 1.58 vs 1.70) -- the gain is in WHERE the bits go
    (K > V: eff_k 1.67 / eff_v 1.49 vs 1.64 / 1.76) and in the per-layer W allocation, not
    in the W/KV split. At 4.71 the new pick is KV-poorer (eff_kv 2.25 vs 2.53) and loses.
    (a) CORRECTION: I called 4.17 GiB "the model's floor" because the best of 200 pool archs
        scored 19.7. The search found 36.4 there -- the floor was the pool, not the space.
    (b) Single seed, and three things changed at once vs the baseline (quantizer HQQ->AWQ,
        objective 8-doc->4-doc, NSGA3->two-stage). +21.5 at 4.17 is far outside the ~5-pt
        search-seed spread; +4.3 / +3.2 / -2.3 / -1.2 are inside it; -6.2 at 4.71 is at its
        edge. The claim is the low-budget gain and its mechanism (fewer loops, fewer
        retrieval failures), not a per-budget ranking.
    (c) COVERAGE GAP: 5.24-5.78 GiB failed with "no arch in the joint stats satisfies the
        COMP_OBJ range" -- the stage-2 archive tops out below 5.22 GiB (the earlier joint run
        reached 5.42). High budgets are saturated (~90) so little is at stake there, but the
        search must span the deployment range; check the stage-1 W-front range / stage-2 box.

81. WHERE ONE SEARCH EVALUATION SPENDS ITS TIME, AND WHAT CAN BE CUT. (2026-09-24; profiles
    995925 rotated / 996331 unrotated, tests/profile_proxy.py: stage-2 evaluator, AWQ table,
    4-doc margin objective, pool idx 90, 1 A100.) PURPOSE: reduce search cost from the
    evaluation side, not by weakening the proxy.
    (a) One evaluator.eval() = 6.2 s, which INCLUDES the weight rebuild (eval calls sample()).
        CUDA self time: linear-layer GEMMs 2.49 s (41 %) | tensor copies 1.24 s (21 %; of which
        0.56 s is the H2D copy of the pinned-CPU FP16 master during the rebuild) | elementwise
        + reductions from KV fake-quant / ThinK scoring / pseudo-quant ~1.3 s (21 %) |
        attention 0.55 s (9 %). Scoring the 128-token answer in 4 chunks costs 0.6 s (10 %).
    (b) KV ROTATION IS FREE: unrotated eval 6.27 s vs rotated 6.18 s.
    (c) So ~40 % is the unavoidable forward, and ~half is overhead that does not change any
        value: master H2D (0.56 s), fake-quant/pseudo-quant elementwise + casts (~1.5-2 s).
    (d) RACING (offline, Llama 32-doc dump restricted to the 4 chosen docs): score every
        candidate on doc 12 first and finish only the best half -> the 4-doc best of every
        10- or 30-arch window survives in 100 % of windows, at 62 % of the proxy cost; keep
        30 % -> 84 % (win 10) / 100 % (win 30) at 48 %. Caveat: pool archs are random; search
        candidates are near-ties (77), where one-doc racing is weaker, and the surrogate
        would need the rejected archs' values (partial) handled explicitly.
    DECISIONS: go now -- AWQTableModel keeps the FP16 master on the GPU when >= 24 GB would
    remain free (exact; -0.56 s/eval; picked up by the queued stage-2 jobs). Next pipeline --
    arch-parallel evaluation (no duplicated rebuild across GPUs, ~2x GPU efficiency) and a
    fused KV fake-quant kernel if (c) still dominates after that. Racing: promising (-~25 %
    of eval overall) but needs a search-side design; not before the current result. No-go:
    stride 128 (tau loss), shorter context (<= 1.4x, 80), rotation shortcuts (it is free).

80. A CHEAPER PROXY? THE CONTEXT-LENGTH ROUTE BUYS AT MOST 1.4x. (2026-09-24; canary 995477,
    pool idx 90, correlation.py --w_method awq_table, dir m_awqt.) PURPOSE: the search is
    too slow; find a proxy that keeps in-box agreement at lower cost.
    (a) Measured cost per arch (proxy only, 1 GPU):
          gov_margin_pp128_s32_chat           8 docs x 8K    7.9 s   (current 8-doc)
          gov_margin_pp128_s32_chat_d4L       4 docs x 8K    3.9 s   (current 4-doc objective)
          gov_margin_pp128_s32_chat_sl4096    8 docs x 4K    4.2 s
          gov_margin_pp128_s32_chat_sl2048    8 docs x 2K    2.8 s
          ..._sl4096_n32 / _sl2048_n32       32 docs        16.9 / 11.3 s
        Cost does NOT fall linearly with context: 4x fewer tokens (sl2048) is only 2.8x
        cheaper than 8-doc 8K and 1.4x cheaper than the 4-doc objective -- the stride-32
        chunked decode of the 128-token answer window and per-call overheads are fixed.
        Among already-measured proxies (all with timing logs) nothing is faster at equal
        quality: d2L 1.9 s doubles pick regret; wikitext 1.4 s costs ~0.5 pts (79).
    DECISION: no-go on the 200-arch pool run for the short-context proxies -- even a perfect
    result caps the saving at ~1.4x over the 4-doc objective. The search-time levers that
    remain are execution, not proxy: arch-parallel evaluation (no duplicated weight build
    across GPUs, ~2x GPU efficiency) and iteration count (78).
    (b) SIDE FINDING, AWQ-table metric vs pool: same weights (71) but the table path loads
        the FP16 model through get_hfmodel with attn_implementation='sdpa', while the AWQ
        path (BASE.load_model) uses flash_attention_2; margin at idx 90 is 1.3496 vs the
        pool's 1.3535 (-0.3 %). Far below the ~10 % document noise (77), so it cannot
        reorder picks materially, but for exact parity the table path should load with
        flash_attention_2 -- changed for the NEXT pipeline, not mid-run (the running
        stage 1 would otherwise mix two attention kernels).

79. PROXY SPEED vs SELECTION QUALITY, AND WHERE THE SEARCH TIME ACTUALLY GOES.
    (2026-09-24, offline + logs.) PURPOSE: the search is too slow; decide whether to buy
    speed by changing the proxy (wikitext, the original choice) or by changing how it runs.
    (a) Measured per-arch metric time (mean over >= 20 correlation_eval logs) vs in-box
        agreement with RULER and mean pick regret over the pool windows:
                                      sec    Llama tau / regret     Qwen tau / regret
          gov_margin (current)        6.8-8.2   0.691 / 0.91         0.765 / 0.67
          wt2_margin_pp512_s128_chat   1.4      0.623 / 1.45         0.738 / 1.07
          wt2_jsd_pp512_s128_chat      1.4      0.604 / 1.71         0.716 / 1.57
        wikitext is ~6x faster and costs ~0.5 RULER pts of pick regret on both models
        (transition band: Llama 1.61 -> 2.16, Qwen 1.04 -> 1.82). A real, not negligible,
        price -- the protocol-matched long-document proxy earns its cost.
    (b) In the running joint stage 2 an iteration is 465 s for 50 candidates = 9.3 s per
        arch, of which 8.2 s is the proxy and ~1.1 s the AWQ-table build. The time is the
        8 x 8192-token forward, sequentially on ONE GPU. second_search already shards the
        calibration batches over accelerate processes (8 documents >= N), so running it on
        4 GPUs cuts wall clock ~4x with identical numbers; 50 iterations instead of 100 halves
        it again (78: box-best within 0.8 % of final at 50, below the 10.6 % document noise).
    DECISION (go): keep the gov_report margin proxy; buy the speed from the execution.
    Joint stage 2 defaults: 4 GPUs (iter/second_search.sh NGPU=4, N_PROC = #GPUs for
    non-pool methods), ITERATIONS=50. Expected wall clock ~13 h -> ~2 h. Validation run
    994864 (seed 0, 4 GPUs); the 1-GPU runs are replaced once it passes iteration 1.
    If GPU-HOURS (not wall clock) become the binding constraint, wt2_margin is the fallback,
    at the cost in (a).

78. HALF THE SEARCH ITERATIONS BUY NOTHING THAT GENERALISES. (2026-09-24, offline.)
    PURPOSE: the cost perspective -- the pipeline's GPU time is dominated by iterations
    whose improvement may sit below the objective's own noise (77: ~10.6 % document noise).
    Best archive loss per bin / deployed budget box, relative to the FINAL archive:
      W-axis stage 1 (2609182124, 200 it)   iter 50: +7.2 %  100: +2.3 %  150: +1.0 %
      PSI stage 2   (2609200549, 200 it)   iter 50: +0.9 %   80: +0.16 % 150: 0 %
      joint stage 2 (2609200551, 200 it)   iter 50: +0.8 %   80: +0.31 % 100: 0 %
    After ~100 iterations the remaining gains are 0-2 %, an order below the document noise
    that decides the in-box pick, i.e. they fit the 8 documents, not the benchmark.
    DECISION (go): defaults W-axis stage 1 ITER 200 -> 100 (search.sh), joint stage 2
    ITERATIONS 200 -> 100 (second_search.sh), PSI 200 -> 100 (iter launcher). [KV axis measured
    later: best-per-bin above final at 50 / 100 iters = 0.46-0.72 % / 0.30-0.40 % on two KV
    archives (2609182159, 2609231854) -- it converges FASTER than the W axis; KV ITER 200 -> 100
    as well. Joint stage 2 later cut to 50 (79).] Applied now: the AWQ W-axis stage 1 (992482) was stopped at
    iter 110 and its iter_110 archive pinned; AWQ joint stage 2 launched with seeds 0/1
    (994236/994237, 100 iters). Saves ~10 h of stage 1 and ~50 % of every stage 2.

77. THE FINAL PICK IS AN ARGMIN OVER HUNDREDS OF NEAR-TIES UNDER A 10 % DOCUMENT NOISE.
    (2026-09-24, offline.) PURPOSE: the selection perspective -- how much of the in-box
    pick is decided by the proxy's documents rather than by the architecture?
    (a) Document-sampling noise of the 8-document margin loss (Llama 32-doc dump, 194
        archs): the per-arch sd over documents / sqrt(8), relative to the mean, has median
        10.6 %. This is the part of the objective that is specific to THOSE 8 documents
        and does not generalise to other text (or to RULER).
    (b) Inside the deployed budget boxes (+-0.025 GB) of the stage-2 archives, the number
        of archs within 1 such sd of the box's best loss:
          PSI   4.17:146/343  4.35:130/578  4.53:35/627  4.71:37/503  4.89:81/405 ...
          joint 4.17:77/414   4.35:89/351   4.53:73/288  4.71:25/280  4.89:56/206 ...
        So the argmin picks one of 25-150 statistically indistinguishable candidates, and
        the winner is partly the arch that happens to fit the 8 documents best (optimizer's
        curse on the objective itself; cf. 70, the same effect on the quantizer).
    (c) Consequences: this is WHY more documents help held out (74(d), 76: all-32 better on
        both models, noise /2). It also predicts a cost for the running 4-doc Llama arm:
        4 documents have ~1.4x the noise of 8, so its better-aligned documents must beat a
        noisier argmin. A post-hoc re-measure of the near-ties is ruled out (no re-rank, by
        instruction), so the lever is the objective's document count during the search.
    DECISION: after the 4-doc and 8-doc AWQ arms report RULER, run the label-free n=32
    Llama arm if affordable (eval ~3-4x per arch); for Qwen use n=32 from the start.
    [2026-09-24 REVISED: the 4-doc search arm (993417/993418) was cancelled and no n=32
    search arm will run. A search-level A/B cannot resolve this: the expected effect
    (~0.3-0.4 pts pick regret) is an order below search-seed spread (~5 pts, 53). The
    document count is decided from the held-out pool analysis alone (74(d), 76, 77).]

76. THE CHOSEN-DOCUMENT GAIN IS LLAMA-SPECIFIC; MORE DOCUMENTS HELPS BOTH MODELS.
    (2026-09-24, offline, same held-out design as 74(d): documents chosen on half the
    archs, scored on the other half, 60 splits. Qwen 32-doc dump gov_tok_pp128_s128_chat_n32,
    193 archs -- Qwen's own pp512 protocol has only an 8-doc dump.)
    PURPOSE: decide whether the 4-doc objective (74(d)) is a general recipe before
    using it on Qwen.
      objective                    Llama tau / regret    Qwen tau / regret
      8 docs (current)               0.735 / 1.43          0.787 / 0.81
      all 32 docs                    0.762 / 1.15          0.816 / 0.63
      4 by RULER tau (held out)      0.769 / 1.01          0.783 / 0.75
      4 by consensus (no labels)     0.729 / 1.38          0.791 / 0.80
      Llama's 4 docs on Qwen             --                0.784 / 0.76
    (a) On Qwen, choosing 4 documents with RULER labels does NOT beat 8 (tau 0.783 vs
        0.787), and Llama's documents do not transfer. The Llama 4-doc gain is real held
        out over ARCHS but is a per-model fit to that model's RULER labels.
    (b) ALL 32 documents helps on BOTH models, needs no labels, and is the robust choice:
        +0.027 / +0.029 tau, regret -0.28 / -0.18 pts. Cost: 4x the documents (with the
        AWQ table the eval is metric-dominated, so roughly 3-4x per arch).
    DECISION: keep the running Llama 4-doc arm (993417/993418) -- it tests the stronger
    but model-specific option. Do NOT use chosen documents for Qwen; its objective should
    move to n=32 documents. A Llama n=32 arm is the label-free control if the 4-doc arm
    wins on RULER (otherwise the win could be the label fit).

75. TAIL AGGREGATION OF THE MARGIN LOSS DOES NOT HELP THE PICK. (2026-09-24, offline, Llama
    32-doc token dump, 194 archs, 37 windows.) PURPOSE: RULER is exact-match, so a few
    badly-eroded answer tokens may matter more than the average one; test whether a tail
    statistic of relu(m_teacher - m_student) ranks archs better than the mean.
      aggregation                        in-box tau   pick regret
      mean (current)                       0.718        1.15
      p75 / p90 / p99                      0.732 / 0.750 / 0.721   1.51 / 1.51 / 1.20
      median                               0.652        2.77
      max per doc                          0.599        2.71
      flip rate                            0.667        1.99
      mean on docs 12/2/29/27 (74d)        0.775        0.85
    p90 raises tau but makes the argmin WORSE (regret 1.15 -> 1.51): it orders the middle
    of a window better and the top worse, and selection only uses the top. No-go; the
    mean stays. The document choice (74d) is the lever, not the aggregation.

74. FOUR MORE PERSPECTIVES TESTED OFFLINE (2026-09-24, zero GPU). PURPOSE: find where the
    search objective or the search itself still leaves benchmark accuracy on the table.
    (a) TASK-MATCHED DATA DOES NOT BEAT THE PROTOCOL-MATCHED PROXY. needle_* metrics
        (RULER-style synthetic retrieval text, and contaminated in their favour: same
        generator + seed as RULER) vs the current objective, in-box tau vs RULER:
        Llama best needle_jsd_pp128_s32 0.646 < gov_margin_pp128_s32_chat 0.691;
        Qwen best needle_nll 0.658 < gov_margin_pp512_s128_chat 0.765. Matching the
        benchmark's answer-window protocol matters (4, 52); matching its text does not.
    (b) SEARCH EFFORT IS NOT THE LOW-BUDGET BOTTLENECK. Measured archs per memory band in
        the stage-2 archives: the 4.0-4.44 GB bands hold 3600 (PSI) / 3560 (joint) /
        6260 (NSGA3) evaluations, as many as any band. The 4.17/4.35 GB losses are not
        from under-sampling.
    (c) ROTATION DOES NOT DISPLACE ThinK PRUNING. On the KV-axis fronts (W=4), low eff_kv
        still prunes ~50/128 K and ~55/128 V channels at 2 bits with or without rotation
        (unrotated HQQ 53/57, rotated HQQ 50/56, rotated AWQ 47/55); rotation lowers the
        front loss there (0.703 -> 0.624 -> 0.602). No search-space change indicated.
    (d) CHOSEN CALIBRATION DOCUMENTS, HELD OUT PROPERLY. Per-document margin loss from the
        32-doc dump (gov_tok_pp128_s32_chat_n32, 194 archs); documents chosen on HALF the
        archs, scored on the OTHER half, 60 random splits:
          objective                         in-box tau   pick regret (RULER pts)
          8 docs (current, docs 0-7)          0.735          1.43
          all 32 docs                         0.762          1.15
          4 by consensus (no labels, 54)      0.729          1.38
          4 by RULER tau on half A            0.769          1.01
          fixed [12,2,29,27] (46, all labels) 0.790          0.74   <- leaks the test half
        So: a RULER-chosen 4-doc objective is a REAL but modest gain held out (+0.034 tau,
        -0.42 pts regret, ~30 % less regret) at half the evaluation cost; 46's 0.78 was
        partly in-sample. CORRECTION TO 54: the label-free consensus choice does NOT
        survive held-out (0.729 vs 0.735 for 8 docs) -- the "no labels needed" claim is
        withdrawn. All 32 docs is the label-free alternative (+0.027 tau, 4x cost).
    DECISION: (a)-(c) no-go. (d) go: make doc_ids search-legal (evaluator + search.py +
    second_search.py + metric_task.sh, doc set in the SAVE tag) and run it as the NEXT
    two-stage arm after the current AWQ pipeline, so the quantizer effect and the
    objective effect are measured one at a time.

73. TWO SEARCH-SIDE IDEAS KILLED FOR FREE ON THE QWEN POOL DUMPS. (2026-09-24; 200 archs,
    per-example RULER dumps + per-layer arch; partial rank correlations controlling for
    memory and total eff_kv; scripts scratchpad layer_localize.py and an inline loop check.)
    PURPOSE: both would add a prior/guard to the search for the residual RULER failures;
    test first whether the search objective already sees what they would add.
    (a) LAYER-LOCALIZED KV PRIOR -- not needed. RULER's dependence on per-layer K precision
        is real and uneven (K bits in layers 0, 1, 3, 18 help: +0.28..+0.41; in 13, 16, 25,
        26 they are budget wasted: -0.24..-0.36; permutation null for the max over 28
        layers = 0.22). But the search objective gov_margin_pp512_s128_chat shows the SAME
        per-layer loading: Spearman over layers 0.95, no layer off by more than 0.25. The
        search already allocates KV by layer the way RULER wants; a prior adds nothing.
        (Caveat: 158/200 distinct K vectors, pool built from per-axis fronts, so loadings
        share structure; the agreement, not the layer ranking, is the claim.)
    (b) GENERATION-DEGENERATION GUARD -- not needed on Qwen. Degenerate-loop rate is 4.5 %
        (max 34 %) in the lowest band and <= 1 % above 4.0 GB, but within windows the
        proxy's rank error does not track it (corr 0.01): the teacher-forced proxy already
        ranks loopy archs down. Untestable on Llama (no 16K per-example pool dumps), where
        the 4.17 GB pick loops 24 % (60).

72. STAGE 1's W AXIS, SCORED WITH HQQ, ORDERS ITS OWN BEST CANDIDATES AT RANDOM WITH
    RESPECT TO THE DEPLOYED AWQ -- SO THE W AXIS MUST BE AWQ-SCORED TOO. (2026-09-24.)
    PURPOSE: stage 2 can only recombine W allocations stage 1 kept; if HQQ misorders
    the competitive 2-bit/3-bit W configs, an AWQ-scored stage 2 inherits a biased pool.
    DESIGN: W-axis archive 2609182124 (HQQ, KV4, 8442 archs); in each of 20 wbits bins
    the 8 lowest-HQQ-loss archs (the set that decides front membership) = 160 archs,
    re-measured by ONE script (tests/wfront_awq_rescore.py) under hqq (992424) and
    awq_table (992425) -- same protocol, same code, so the difference is the quantizer.
    HQQ re-measure reproduces the archive: median |rel diff| 0.37 %.
      global Spearman(HQQ, AWQ) over the 160         0.880
      WITHIN-bin Kendall tau, mean over 20 bins      0.074   (~ no agreement)
      HQQ's best == AWQ's best                       3 / 20 bins
      AWQ loss of HQQ's pick above the AWQ best      3.6 % mean; 0.00-0.055 absolute
        2.3-3.8 bits: 0-4 %  |  3.9-4.1 bits: 12-15 %, i.e. HQQ picks the WORST of 8
    (a) Same shape as 69 (pool archs) and 70 (deployed picks): HQQ and AWQ agree ACROSS
        bit widths and disagree INSIDE one. Inside a bin HQQ's order of its own top-8 is
        uninformative about AWQ's.
    (b) Size: the regret is small against a bit step at low bits (a 0.1-bit step moves
        AWQ loss 0.1-0.18; the worst regret below 3.9 bits is 0.055) but not negligible,
        and near 4 bits HQQ systematically picks the worst candidate.
    (c) Limit: only HQQ's top-8 per bin were measured, so an AWQ-best config HQQ ranked
        lower is not ruled out -- which makes (a) a LOWER bound on the damage.
    DECISION (go, already running): score BOTH stage-1 axes with the AWQ table
    (992482 wbits, 992483 eff_kvbits, rotation on, dirs 2609240335_*_rot_awqt_*), then
    stage 2 (joint) with the AWQ table; benchmark with post_search RULER@16K.

71. AN EXACT AWQ LOOKUP TABLE: run_awq REPRODUCED BIT FOR BIT, ~1.4 GPU-h ONCE.
    (2026-09-24; quant/awq_table.py, launcher sbatch/actquant/awq_table.sh; Llama-3.1-8B,
    AWQ.run() defaults: pileval 128x512, g128, zero point, asymmetric clip, bf16.)
    Implements 69(e). Per layer the table holds every scale and clip run_awq could produce,
    keyed by the bits each one depends on: scales qkv 27 / gateup 9 / down 3; clips
    v 27 / o 3 / gate 9 / up 27 / down 3 (up_proj depends on the DOWN bit as well, because
    the up->down scale divides up's rows -- 69(e) had it at 9; corrected here). The v->o
    group is absent on GQA models and the builder refuses non-GQA ones.
      build     156 s / layer (run_awq: 15.5 s), 32 layers over 4 jobs, 2.3 GB on disk
      verify    3 archs (PSI picks at wbits 2.45 and 3.20, one random) against a fresh
                run_awq: 96 scales + 160 clips each, max |diff| = 0 on every tensor
      lookup    2.3-6.6 s (torch.load of 32 files) vs run_awq 439-497 s
      BUILD     1.6 s per arch end to end on a resident GPU model (restore FP16 block
                params from a pinned CPU master, table cached in RAM, apply_awq), 3 archs x
                2 passes, flat -- FASTER than an HQQ bank swap (~5 s) and ~290x faster than
                run_awq. One-off setup 26 s. So AWQ-scored search costs the same as HQQ-
                scored search, for PSI and joint alike; the cost argument for HQQ is gone.
      END TO END  every one of 288 block tensors of the table-built model -- built for
                arch B right after a DIFFERENT arch A, i.e. through the restore path -- equals
                get_quantized_model('awq', B) exactly (max |diff| 0). The table model IS the
                deployed AWQ model.
    PURPOSE / NEXT: this exists to test 70's open question directly -- does scoring the
    two-stage search with the deployed quantizer pick better RULER archs? Wired as
    --w_method awq_table (evaluator.py, second_search.py --awq_table, second_search_new.sh).
    Queued A/B (2026-09-24): PSI stage 2, identical inputs (kv4 W archive 2609182124 +
    ROTATED KV archive 2609231854, rotation on), HQQ-scored 992011 vs AWQ-table-scored
    992012, both waiting on stage-1 job 990217; then post_search + RULER on both.
    auto_scale_block gained an optional `groups` filter (default None = unchanged path).
    The table is only valid for the settings in its meta.json; building it for another
    model / calib set is the same ~1.4 GPU-h.

70. THE TWO-STAGE SEARCH WINS ITS OWN OBJECTIVE BY 13-17 % AND LOSES ALL OF IT IN THE
    HQQ -> AWQ TRANSFER. THIS, NOT THE PREDICTOR, IS WHY 57's NEW OBJECTIVE DID NOT HELP
    PSI / JOINT. (2026-09-23; zero compute: every unrotated, no-re-rank post_search of the
    three gov_margin_pp128_s32_chat archives records BOTH the pick's archive loss (HQQ,
    what the search minimised; results.csv 'pred_metric') and its loss re-measured under
    the deployed AWQ quantizer on the SAME 8 documents (results.csv metric value). Source
    hashes: 2b1311de NSGA3 2609190520, 2ac37d10 PSI 2609200549, c4e2c1e1 joint
    2609200551. RULER from 57. Script: scratchpad arm_decomp.py.)
      budget GB           4.17  4.35  4.53  4.71  4.89  5.07  5.24  5.42  5.60
      HQQ loss   NSGA3   2.041 1.272 0.887 0.675 0.536 0.416 0.350 0.309 0.317
                 PSI     1.725 1.196 0.820 0.563 0.425 0.355 0.281 0.243 0.231
      AWQ loss   NSGA3   1.749 1.306 1.103 0.910 0.750 0.626 0.541 0.404 0.424
                 PSI     1.614 1.364 1.052 0.870 0.825 0.607 0.547 0.515 0.413
      RULER      NSGA3    12.7  46.6  57.5  82.9  87.3  89.5  89.4  91.6  90.5
                 PSI      18.1  34.6  61.1  79.3  85.7  87.1  89.8  90.6  91.2
      PSI   vs NSGA3 (9 budgets): HQQ loss -16.6 % (better 9/9) | AWQ loss +2.3 %
                                  (better 5/9) | RULER -1.2 | sign(AWQ) = sign(RULER) 6/9
      joint vs NSGA3 (8 budgets): HQQ loss -12.9 % (better 8/8) | AWQ loss +3.0 %
                                  (better 4/8) | RULER -2.1 | sign(AWQ) = sign(RULER) 6/8
    (a) The two-stage arms are the BETTER OPTIMIZERS: lower search-objective loss at every
        budget, by a wide margin. On the same documents under the deployed quantizer the
        advantage is gone (mean +2-3 %, a coin flip per budget), and RULER follows the
        AWQ number, not the HQQ one. Same documents on both sides, so this gap is the
        QUANTIZER, not calibration-set overfitting.
    (b) READING: a stronger optimizer exploits proxy-specific structure harder (Goodhart;
        the optimizer's curse). 69 showed HQQ misorders archs inside a box exactly where
        2-bit layers are common; the two-stage method amplifies it because its stage-1
        W-axis front is itself built by ranking 2-bit per-layer configs under HQQ, and
        stage 2 then recombines those fronts. 57's explanation ("a better objective only
        helps where the search measures it") is superseded: PSI/joint DID measure it --
        under the wrong quantizer.
    (c) CONSEQUENCE. The default two-stage search is currently bottlenecked by its scoring
        quantizer, not by its surrogate or its objective. Making the search score with
        AWQ (69(e): exact per-layer AWQ database) is the highest-leverage change available,
        and it must cover the W-axis stage 1 as well as stage 2.
    (d) LIMITS. One seed per arm; the AWQ re-measure is a single deterministic value per
        pick, but RULER per pick carries ~2 pts sd (65). The claim is (a)'s 9/9 vs 5/9
        pattern, not any single budget.
    (e) WHAT IS NOT SHOWN (2026-09-23 note). All three arms are HQQ-scored, so 70 shows
        that the two-stage arms' EXTRA HQQ gain does not survive AWQ; it does not show that
        an AWQ-scored search would pick better RULER archs. That needs the direct A/B:
        the same stage 2 scored with HQQ vs with AWQ, both benchmarked. Verified: every
        arm's pred_metric is a MEASURED archive loss (post_search.select_joint), not a
        surrogate prediction, so surrogate optimism is not the explanation.

69. THE SEARCH'S QUANTIZER IS NOT THE DEPLOYED ONE, AND INSIDE A BUDGET THAT COSTS
    ~3.5 RULER POINTS IN THE TRANSITION BAND. (2026-09-23; Llama pool 2607301912, the
    120 archs below 4.49 GB -- the two bands where every arm loses (49, 57). Proxy
    re-measured with HQQ weights (jobs 989987 + 120-job fan-out, dir m_hqq, kv_rotate
    OFF to match the pool's unrotated AWQ labels); RULER labels are the pool's AWQ
    RULER@16K. 23 windows of 10 archs, stride 5. Script: scratchpad hqq_transfer.py.)
    Every search arm (NSGA3, stage 1, PSI, joint) scores archs with HQQ weights for speed
    and deploys AWQ. This transfer comes from AMQ (EMNLP'25), whose evidence is that the
    HQQ and AWQ/GPTQ PARETO FRONTS align for weight-only perplexity. Selection needs a
    stronger property -- the same ORDER inside an iso-memory box -- and it had never been
    checked in the joint W/KV, 2-bit, 16K-retrieval regime.
      gov_margin_pp128_s32_chat         in-box tau      regret      hit
                                        AWQ    HQQ    AWQ   HQQ   AWQ  HQQ
        all 23 windows                 0.689  0.503   1.16  3.73   57%  35%
        < 4.19 GB   (7)                0.709  0.611   0.12  0.48   71%  57%
        4.19-4.49   (16)               0.681  0.456   1.61  5.16   50%  25%
      gov_jsd_pp128_s32_chat: same picture (4.19-4.49: tau 0.679 vs 0.364, regret
      2.14 vs 6.19).
    (a) THE GLOBAL NUMBER HIDES IT. Spearman(AWQ proxy, HQQ proxy) over the 120 is
        0.973 -- by the AMQ criterion HQQ "transfers". Inside a box it does not:
        tau(AWQ) - tau(HQQ) > 0 in 17/23 windows, mean +0.186, arch-bootstrap 95% CI
        [0.097, 0.275]. Same lesson as finding 1 (global correlation is not the
        selection-relevant number), now applied to the quantizer instead of the metric.
    (b) THE MECHANISM, AND IT IS FINDING 49's SYMPTOM. Within a window, the HQQ-minus-AWQ
        proxy gap correlates with wbits at -0.60 (mean over 23): HQQ penalises LOW-W
        archs more than AWQ does. At fixed memory, a small wbits shift buys a large
        eff_kv shift (1 W bit ~ 0.81 GB vs 1 eff_kv bit ~ 0.125 GB, 49(a)), so the HQQ
        pick is KV-STARVED: eff_kv 1.650 vs 1.825 (AWQ pick) vs 1.918 (RULER-best),
        wbits 2.562 vs 2.538 vs 2.523. Finding 49 saw the deployed picks at 4.17/4.35 GB
        sit ~0.5 eff_kv bits below the best pool arch and blamed the METRIC's W/KV
        loading; part of that gap is the SEARCH QUANTIZER.
    (c) WHY THE TRANSITION BAND. At <4.19 GB most archs are broken for either quantizer
        (small regrets for both); above 4.49 GB 4-bit layers dominate and HQQ ~ AWQ. The
        disagreement lives where 2-bit layers are common but the model still works.
    (d) WHAT IT DOES NOT SHOW. These are pool archs, not search output, and the
        regret gap (non-overlapping windows: HQQ worse 3 / better 2 / tie 7) is noisier
        than the tau gap; the tau CI is the claim. The KV-axis stage 1 fixes W at 4 bits,
        where HQQ ~ AWQ, so it is largely unaffected; the damage is in any stage that
        ranks archs WITH 2-bit weights -- the W-axis stage 1 and every stage 2.
    (e) THE FIX IS CHEAPER THAN IT LOOKS. In quant/awq_utils/pre_quant.py run_awq each
        block's scale/clip search sees FP16 inputs (inps is propagated BEFORE the block
        is scaled/clipped), and auto_scale_block's loss for a group depends only on that
        group's own bits: {q,k,v} 27 combos, {gate,up} 9, down 3; clip per linear per
        (own bit, group combo). So AWQ results can be precomputed once per
        (layer, group, bit-combo) -- EvoPress's per-layer database, with AWQ as the
        target quantizer -- and any arch assembled by lookup + pseudo-quant in seconds,
        instead of 8.3 min of run_awq per arch. Estimated one-off cost ~13x one build
        (~2 GPU-h). Must be verified bit-exact against run_awq on a few archs first.

68. ON QWEN, IN-POOL SELECTION IS ALREADY AT THE NOISE FLOOR; A SMALL-BENCHMARK
    RE-RANK DOES NOT HELP. (2026-09-23; offline, zero compute: the 200-arch Qwen pool's
    per-example RULER dumps, 650 prompts x 200 archs; 39 iso-memory windows of 10
    archs, stride 5; per task, prompts split into a SELECTION half and an EVALUATION
    half, 40 random splits; subsets drawn only from the selection half, regret measured
    only on the held-out half. tinyBenchmarks / Anchor-Points idea applied to the final
    pick. Script: scratchpad subset_select.py.)
      rule (inside a window)                       regret  hit   RULER prompts/budget
      proxy argmin (gov_margin_pp512_s128_chat)     0.89   52 %      0
      proxy top-3, pick by 13 / 26 / 65 prompts   1.44 / 1.25 / 1.03   39-47 %  39-195
      proxy top-3, pick by 130 prompts              0.81   52 %    390
      proxy top-5 / all 10, pick by 325 prompts   0.69 / 0.72   52 / 51 %  1625 / 3250
      'discriminative' prompts (highest across-arch variance, leave-window-out) are
      WORSE than random at every size.
    (a) A small benchmark subset makes the pick WORSE than the proxy until it reaches
        ~130 prompts per candidate, and even running 325 prompts on all ten archs only
        buys 0.2 pts. The 0.6-0.7 that remains is the evaluation half's own noise, so
        the proxy is within ~0.2 pts of what can be resolved at n=650.
    (b) Per band the proxy's regret is 0.4-1.4 against 3.7-10.6 pts of best-minus-median
        spread, i.e. it captures ~85-90 % of the in-window gain. Only the transition
        band (4.21-4.48 GB) shows a real gap (1.16 vs 0.21), and closing it costs a
        near-full RULER on every candidate.
    (c) CONSEQUENCE. On Qwen the remaining headroom is NOT in choosing among the
        candidates, it is in which candidates the SEARCH produces. The Llama pool has
        only per-task scores at 16K (no per-example dumps), so this cannot yet be
        repeated there, and Llama is where 49/57 show the losses (4.17 / 4.35 GB).

67. THE FAILURE MODES SPLIT ACROSS THE TWO AXES, AND THAT KILLS 66(h)'S PREDICTION
    BEFORE IT COSTS A GPU HOUR. (2026-09-23; the WHOLE 200-arch Qwen pool, which
    already carries a full 13-task RULER score AND a per_example_s0.jsonl dump for
    every arch -- 130,000 paired generations, zero new compute. Each base failure
    classified by the 66(e) rule; partial Pearson controlling for TOTAL memory,
    which spans 3.82-5.40 GB over the 200.)
      failure SHARE (mode / all failures) | vs wbits | vs eff_kv | vs K-share
        no_answer_emitted                 |  -0.423  |  +0.424   |   -0.016
        needle_corrupted                  |  +0.414  |  -0.416   |   -0.231
        wrong_content                     |  +0.239  |  -0.239   |   +0.126
        ACCURACY                          |  -0.635  |  +0.636   |   +0.409
      raw COUNT per 650                   | vs wbits | vs eff_kv | vs K-share
        no_answer_emitted                 |  +0.399  |  -0.400   |   -0.305
        needle_corrupted                  |  +0.610  |  -0.611   |   -0.380
        wrong_content                     |  +0.701  |  -0.703   |   -0.377
    (K-share = eff_k/(eff_k+eff_v). wbits and eff_kv are near-mirrors here because
    at fixed memory the two axes trade against each other; report them as ONE
    W<->KV axis, not two findings.)
    (a) THE RESULT. Every failure mode falls with more KV at fixed memory, but
        they fall at DIFFERENT rates, so the residue shifts: needle_corrupted and
        wrong_content fall fastest (-0.61, -0.70) and no_answer_emitted slowest
        (-0.40), which is why its SHARE rises (+0.42) even as its count drops.
        That reproduces 66(h)'s five-arch budget sweep on 200 archs.
    (b) THE PART THAT REFUTES 66(h). The K<->V SPLIT moves needle_corrupted
        (-0.231) and does NOT move no_answer_emitted (-0.016, i.e. nothing). So
        every K-side lever we have been able to measure -- the scalar K/V split
        here, and ROTATION in 62/66(e) -- acts on FIDELITY failures and leaves
        RETRIEVAL failures alone. 66(h) predicted per-RoPE-block key precision
        would do the opposite and cut no_answer_emitted. It is a refinement of K
        ALLOCATION, and K allocation demonstrably does not touch that mode. The
        prior on Block-GTQ / RateQuant paying for its search-space cost is now
        clearly worse, so it is DEMOTED, not scheduled.
        Honest limit: K-share here is the SCALAR per-layer K-vs-V bit split, while
        Block-GTQ is a WITHIN-head_dim, frequency-structured allocation. It is not
        logically impossible that the second reaches what the first cannot. But we
        now have zero evidence for it and one measurement against it, and that is
        the right basis for not spending the GPU hours.
    (c) WHAT THE RESIDUE ACTUALLY RESPONDS TO. no_answer_emitted answers to the
        W<->KV split (-0.423 share / +0.399 count vs wbits) and to nothing else we
        control. So the lever on retrieval failures is not a new KV primitive at
        all -- it is spending fewer bits on WEIGHTS. Next check, and it is free:
        does the DEPLOYED front already sit at the pool-optimal W<->KV allocation,
        or are our searches systematically buying too many weight bits? A
        mis-allocation there is worth more than any primitive we have measured.
        [2026-09-23 note: finding 49(b) had already done this for the MCKP arm --
        picks lose ~6 pts at 4.17/4.35 GB by sitting ~0.5 eff_kv bits W-heavy, and
        win above 4.5 GB. Not a new check; see 68-69 for what followed.]
    (d) METHOD NOTE WORTH REUSING. This cost nothing because the pool had ALREADY
        dumped per-token predictions and logits for all 200 archs; we had been
        reading only the scalar RULER mean off it for weeks. Before proposing any
        new experiment, check whether the existing dumps already answer it --
        here they overturned a prediction that would otherwise have cost ~5 GPU-h
        to falsify.

66. ROTATION TRANSFERS TO A SECOND MODEL, AND THE GENERATIONS SHOW WHAT IT FIXES.
    (2026-09-23; Qwen2.5-7B-Instruct, the 200-arch correlation pool
    2608120441_..._metric_eff_kv01599_r, five archs spanning the eff_kv range,
    jobs 988978-988982, dir m_rot; Qwen's own protocol gov_margin_pp512_s128_chat,
    attn_sink 8, seed 0, kv_rotate=True verified from meta.json. Base labels are
    the pool's own top-level result_<idx>.json, same seed and same evaluator.)
      idx | eff_kv |  base   rot   delta | proxy moved
      137 |  1.13  |  25.9  33.9   +8.0  |  -1.6 %
      124 |  1.30  |  35.3  45.0   +9.7  |  -0.6 %
      117 |  1.59  |  48.4  57.4   +8.9  |  -1.7 %
      131 |  1.80  |  52.8  58.4   +5.6  |  -1.4 %
      126 |  2.30  |  61.7  67.0   +5.3  |  -0.1 %
    MEAN +7.5 over the five. Every one is outside 65(a)'s +-4 single-seed bar, so
    this does not need a seed sweep to stand; it is the FIRST primitive in the
    project to replicate on a second model. Everything else we tried (sinks 63,
    basis 64, key-token metrics 12/17, LongPPL) nulled or stayed Llama-specific.
    (a) THE DOSE RELATION HOLDS ON QWEN TOO, SHIFTED UP. Gain decays with eff_kv
        (+8..+10 below 1.6, +5.3..+5.6 at 1.80-2.30) exactly as on Llama, but
        Llama had already fallen to +3.5 by eff_kv 1.80 where Qwen is still +5.6.
        So rotation is worth deploying across Qwen's WHOLE front, not just its low
        band -- a different deployment rule than Llama's, from the same mechanism.
    (b) MY PREDICTION WAS WRONG, IN THE USUAL DIRECTION. I argued from Qwen's 4 KV
        heads (KV-rich archs -> small dose -> small gain) that Qwen would gain
        little; the QKV-bias/key-outlier argument won instead. With 51 and 64 this
        is the THIRD case of proxy deltas failing to predict RULER magnitude. Treat
        "the proxy barely moved" as evidence about the PROXY, not about the change.
    (c) THE PROXY IS EVEN BLINDER HERE THAN ON LLAMA. 0.1-1.7 % loss movement for
        5-10 RULER points, against 2.8-5.4 % on Llama. This hardens 51: a
        proxy-RANKED search cannot discover rotation on either model, so it belongs
        as a FIXED eval-time primitive outside the search, never as a search axis.
    (d) IT IS A HIGH-CHURN TRANSFORM, NOT A STRICT IMPROVEMENT. Paired per-example
        dumps, 650 examples per arch matched on input_sha256 (identical prompts):
          idx | repaired 0->1 | broken 1->0 |  net | broken as % of base-correct
          137 |     109       |     44      |  +65 |  27.2 %
          124 |      95       |     28      |  +67 |  11.6 %
          117 |      85       |     31      |  +54 |   9.1 %
          131 |      75       |     40      |  +35 |  10.9 %
          126 |      60       |     20      |  +40 |   4.8 %
        On the tightest arch rotation DESTROYS a quarter of the answers the
        baseline got right and still wins by a wide margin. The break rate falls
        monotonically with eff_kv, i.e. the churn is worst exactly where the gain
        is largest. A mean RULER score hides all of this; anyone reporting
        rotation as a free win should report the break column with it.
    (e) THE MECHANISM, READ OFF THE FAILURE MODES. Classify each BASE failure and
        ask how often rotation repairs it (pooled over the five archs, 3250 paired
        examples; the conditioning set is base-failures on both sides, so this is
        a like-for-like repair rate):
          needle_corrupted  (right slot, wrong digits: emitted 6981010 for
                             6992010 -- same length, <=2 chars differ)  n= 127  57 %
          wrong_content     (catch-all)                                 n=1013  26 %
          repetition                                                    n=  32  25 %
          no_answer_emitted                                             n= 549  14 %
        Monotone across all five archs (56/55/65/62/50 %). Rotation is ~4x better
        at repairing DIGIT-LEVEL CORRUPTION OF A CORRECTLY LOCATED VALUE than at
        anything else, and WORST where the model never found the needle at all.
        That is the signature of suppressing per-channel K/V outliers: it restores
        the fidelity of what was retrieved, not the ability to retrieve. It also
        It also predicts the TASK profile, and the per-task net churn (pooled
        over the five archs, 250 examples per task) confirms it:
          ruler_vt        +20.8 %   niah_single_1    +8.4 %
          niah_multiquery +14.0 %   ruler_qa_squad   +6.0 %
          niah_multivalue +12.4 %   niah_single_2    +6.0 %
          niah_single_3   +12.0 %   niah_multikey_1  +4.4 %
          niah_multikey_2  +8.8 %   niah_multikey_3  +2.8 %
          ruler_fwe        +8.8 %   ruler_qa_hotpot   0.0 %
                                    ruler_cwe         0.0 %
        The head of that list is the tasks that must read back MANY values
        exactly (vt tracks a variable chain, multiquery/multivalue return
        several needles); the two at exactly zero are the ones whose failures
        are retrieval or aggregation failures, not fidelity failures. But
        qa_squad at +6.0 % is MID-PACK, not near zero -- the first draft of
        this finding claimed the qa_* pair was flat and that was wrong.
        CAVEAT: wrong_content is a catch-all and carries no mechanistic weight;
        the claim rests on needle_corrupted, a narrow well-specified pattern that
        is only 127 of 3250 examples.
    (f) THE LOGITS CORROBORATE RATHER THAN TRACK THE SCORE. Mean top1-top2 margin
        over the first 8 generated tokens, pooled:
          repaired   n= 424   4.92 -> 6.14  (+1.23)
          both right n=1366   7.14 -> 7.66  (+0.52)
          both wrong n=1297   4.49 -> 4.90  (+0.41)   <- still POSITIVE
          broken     n= 163   5.78 -> 5.58  (-0.21)
        Confidence rises even on the ~1300 examples rotation never fixes, so the
        gain is not a reshuffle of borderline cases -- the whole distribution
        sharpens, and the broken set is the only one that moves the other way.
        Output length also falls 5-9 tokens per bucket on 4 of 5 archs (less
        hedging and rambling), which is why (d)'s churn does not show up as
        degenerate text.
    (h) WHERE THE REMAINING QWEN HEADROOM IS, AND A PRE-REGISTERED PREDICTION.
        [SEE 67(b): the prediction recorded below was REFUTED the same day, for
        free, off the pool's existing dumps. The headroom map here stands; the
        proposed lever for it does not.]
        Absolute failure counts per 650 examples, as the KV budget grows:
          eff_kv | needle_corrupted | wrong_content | no_answer_emitted   (base)
           1.13  |        50        |      266      |       150
           1.30  |        29        |      237      |       134
           1.59  |        17        |      180      |       112
           1.80  |        21        |      171      |        89
           2.30  |        10        |      159      |        64
        Every mode shrinks with more KV, so all three are KV-CAUSED and in
        principle addressable -- no_answer_emitted falls 57 % across the range.
        But rotation only removes 9-20 % of no_answer_emitted at a FIXED budget
        (150->129, 134->118, 112->94, 89->71, 64->58) against 20-43 % of
        needle_corrupted. So after rotation the LARGEST KV-addressable and
        rotation-IMMUNE failure mode is no_answer_emitted: 129 of 650 examples
        (20 %) at eff_kv 1.13. Fidelity is the part rotation has taken; RETRIEVAL
        is the part still on the table.
        PREDICTION, RECORDED BEFORE THE RUN (given 66(b)'s record, state it first
        and let it be wrong in public): retrieval depends on the q.k SCORE
        landscape, and low-frequency RoPE dimensions carry the long-range
        positional discrimination that finding a distant needle needs. If
        per-head / per-RoPE-block key precision (Block-GTQ, RateQuant) is worth
        its search-space cost, its gain must show up PREDOMINANTLY as a drop in
        no_answer_emitted, not in needle_corrupted -- i.e. a failure-mode profile
        ORTHOGONAL to rotation's. If instead it mostly moves needle_corrupted, it
        is re-buying what rotation already gives for free and should be dropped.
        Unlike rotation this is a genuine search-space extension, so 66(c)'s
        proxy-blindness argument does NOT automatically carry over; the proxy
        must be re-checked against it rather than assumed blind.
    (g) WHAT THIS DOES NOT SHOW. Single seed per cell, so per-arch deltas carry
        65(a)'s ~1.9-pt paired sd; the ORDERING of +8.0 / +9.7 / +8.9 is not
        resolvable, only the low-vs-high eff_kv split (~+8.9 vs ~+5.5) is. The
        churn and failure-mode results in (d)-(f) are per-example over 3250 pairs
        and do not depend on that.

65. THE RULER NOISE FLOOR, MEASURED AT LAST — AND IT RETIRES SOME OF 60-64's
    DECIMALS. (2026-09-23; idx 90/71/73 x seeds 0/1/2 x {base, rotated} = 18 runs,
    jobs 988519-988590, dirs m_seed{1,2} / m_rot_seed{1,2}; seed is in the measurement
    config so the dirs cannot collide. eval_ruler re-seeds before dataset construction,
    so the seed changes needle placement, i.e. the PROMPTS.)
      idx |  base s0/s1/s2   mean  sd |  rot s0/s1/s2    mean  sd | delta s0/s1/s2   mean  sd   SE
       90 | 26.8 29.6 29.9   28.8 1.7 | 39.3 40.0 39.7   39.7 0.3 | +12.5 +10.5 +9.8  +10.9 1.4  0.8
       71 | 43.8 50.3 47.4   47.2 3.2 | 57.6 57.8 56.0   57.2 1.0 | +13.7  +7.6 +8.6  +10.0 3.3  1.9
       73 | 61.0 63.2 60.1   61.4 1.6 | 64.5 65.7 64.5   64.9 0.7 |  +3.5  +2.6 +4.4   +3.5 0.9  0.5
      POOLED sd: base 2.16, rotated 0.68, PAIRED DELTA 1.87.
    (a) THE NUMBER TO USE. A single-seed RULER score on an unrotated arch carries
        sd ~2.2 pts. A single-seed PAIRED delta (two conditions, same seed, therefore
        the same prompts) carries sd ~1.9 pts, so |delta| below ~4 pts is NOT
        resolvable from one seed. This REPLACES the "~5 pts" of 53 for this purpose:
        that is the spread between whole SEARCH runs (different archs), not RULER
        test-retest, and it was the wrong yardstick for every A/B in 60-64.
    (b) WHAT IT RETIRES. Single-arch deltas quoted to one decimal are gone: idx 71's
        rotation gain is +10.0 +- 1.9 (sd over seeds), not the +13.7 of seed 0 — that
        draw happened to catch a bad baseline (43.8 vs a 47.2 mean). So 62(b)'s K/V
        decomposition (measured at seed 0 only, deltas +9.2/+5.5, +7.0/+4.2,
        +1.6/+3.3) cannot support the per-arch ORDERING it claims: the K-V gaps are
        3.7, 2.8 and 1.7 pts, all inside ~1.9x sqrt(2) = 2.6. The arch-dependence of
        the K/V split is UNPROVEN; only "both >= either single" survives, and that is
        consistent across three archs. 61's band-2 tie-break (0.6) and 63's sink nulls
        (+-0.5) were correctly called noise, but by luck of the right conclusion from
        the wrong threshold.
    (c) WHAT SURVIVES, with the proper bar. Rotation on the archs measured here:
        +10.9 +- 0.8, +10.0 +- 1.9, +3.5 +- 0.5 — all far outside +-4 and positive at
        every seed. The band means of 60/62 (+4.2 low band over 10 budgets, +5.4 over
        8 archs) average many archs and are firmer still. 64's basis null (+-0.4 on
        three archs) is a null against a 4-pt bar, i.e. it CANNOT rule out a real
        effect smaller than ~4 pts — but since the whole rotation effect it would have
        to explain is 3-11 pts, a sub-4-pt basis effect would not change the decision.
    (d) A SECOND, UNEXPECTED RESULT: ROTATION HALVES THE SCORE'S OWN VARIANCE.
        Pooled sd 2.16 unrotated -> 0.68 rotated, on all three archs (1.7->0.3,
        3.2->1.0, 1.6->0.7). A rotated arch stops sitting on the item-flip boundary,
        so its RULER is reproducible. That is an independent argument for the fixed
        primitive: it makes every downstream comparison cheaper, because the same
        resolution needs fewer seeds.
    (e) PROTOCOL GOING FORWARD. Any claim about a single arch needs >= 3 seeds or a
        delta > 4 pts. Claims about a band mean over >= 8 archs may stay single-seed.
        SEED is now an env override in sbatch/actquant/correlation_eval.sh (default 0).

64. THE ROTATION BASIS DOES NOT MATTER: A SEEDED RANDOM ORTHOGONAL MATRIX EQUALS
    THE HADAMARD. THIS CLOSES THE "BETTER BASIS" BRANCH. (2026-09-23; idx 71/90/73,
    --kv_rotate_basis random vs the Hadamard already in m_rot, jobs 988439-988441,
    measure dir m_rot_rand; meta.json verified identical to m_rot except the basis.)
          idx |  base   hadamard  random | proxy: d_had%  d_rnd%
           71 |  43.8     57.6     57.8  |    -5.0        -1.7
           90 |  26.8     39.3     38.9  |    -5.4        -4.8
           73 |  61.0     64.5     64.5  |    -2.8        -3.6
    RULER is identical within +-0.4 on all three. Rotation works by SPREADING ENERGY
    across the quantisation groups; which orthogonal basis does the spreading is
    irrelevant at 16K in this setup.
    (a) CONSEQUENCE — DO NOT BUILD A DATA-DRIVEN BASIS. OSCAR (2605.17757,
        attention-aware PCA + Hadamard + bit-reversal) and RotateKV (2501.16383,
        pre-RoPE grouped-head + channel reorder) exist to find a BETTER basis. If a
        random one already saturates the benefit there is nothing left to capture.
        Their large reported gains (OSCAR: Qwen3-8B RULER-NIAH@16K 19 -> 94 at INT2)
        are against a baseline with no exact-residual window; cf. 63, the same reason
        extra attention sinks do nothing for us. Re-price any window-free KV result
        against residual_length=128 BEFORE building it. This control cost 2 GPU-h and
        replaced a multi-day build.
    (b) LIMIT ON 62(c): THE PROXY PREDICTS SOME ORDERINGS, NOT ALL. It called the K/V
        split correctly on 3/3 archs, but here it is wrong: on idx 71 it rates the
        Hadamard 3x better than random (-5.0% vs -1.7%) and RULER says identical.
        The proxy measures quantisation-error reduction; RULER only moves when that
        crosses a functional threshold (does retrieval work). So proxy deltas predict
        choices that change WHETHER retrieval works, and say nothing about choices
        that merely polish the error once it does. This is the same saturation that
        makes the top budgets uninformative (58c) and is a caution for any future
        "the proxy says X is better" argument.
    (c) The random basis is a sign-corrected QR of a seeded gaussian, so it is exactly
        reproducible; --kv_rotate_basis is a flag (not env, cf. 62d) and is recorded
        in the measurement config, so m_rot / m_rot_rand can never be confused.

63. ATTENTION-SINK 8 -> 64 BUYS NOTHING AT 16K: A CLEAN NULL ON A CONSTANT WE HAD
    NEVER QUESTIONED. (2026-09-23; idx 71/90/73, ATTN_SINK=64 with and without
    --kv_rotate, jobs 988327-988332, measure dirs m_sk64 / m_rot_sk64; settings
    verified in each dir's meta.json BEFORE trusting the numbers, after the env bug
    of 62(d).)
          idx | base(sk8)  sk64   delta | rot(sk8)  rot+sk64  delta
           71 |    43.8    43.5   -0.3  |   57.6      57.4    -0.2
           90 |    26.8    27.3   +0.5  |   39.3      39.2    -0.1
           73 |    61.0    60.7   -0.3  |   64.5      64.7    +0.2
    Every cell is inside +-0.5, i.e. nothing, with or without rotation. Motivation
    was OSCAR (2605.17757: 64 sinks + 256 recent BF16 tokens) and KVSink (COLM 2025:
    the sinks are not only token 0); cost is 0.131 MB per sink token across all
    layers, so 8 -> 64 is +7.3 MB = 0.17% of a 4.4 GB budget — cheap enough to be
    worth one test, and it failed.
    WHY IT DOES NOT TRANSFER: KIVI already keeps the newest residual_length=128 keys
    exact. That window protects the same recent-token attention mass extra sinks are
    meant to protect, so on top of it more FP16 sinks are redundant. OSCAR's INT2
    setting has no such window, which is presumably why sinks matter there. Anything
    from that literature that assumes a window-free cache should be re-priced against
    our residual before it is tried.
    KEEP attn_sink=8. The 7.3 MB is better spent on the KV axis, where 60 measured a
    real effect. sbatch/actquant/correlation_eval.sh now takes ATTN_SINK from the
    environment (default 8) so the sweep is repeatable at another length — the one
    place this could still pay is 64K+, where the residual covers a far smaller
    fraction of the context.

62. ROTATION, REPLICATED IN A SECOND BAND AND DECOMPOSED INTO K AND V. TWO OF
    FINDING 61'S FOUR CLAIMS SURVIVE. (2026-09-23; band 2 = 8 pool archs at
    4.30-4.33 GB, eff_kv 1.19-2.77, jobs 988169-988176; K/V ablation = idx 71/90/73
    with the new --kv_rotate_parts flag, jobs 988232-988237.)
    (a) BAND 2, rotated vs the pool's unrotated labels:
          eff_kv  1.19  1.48  1.75  2.08  2.21  2.29  2.53  2.77
          delta   +9.1  +3.8  +5.4  +5.7  +5.1  +6.5  +4.8  +2.4     mean +5.4
        SURVIVES: every working arch gains (+2.4..+9.1 here, +0.5..+13.7 in band 1),
        and THE ARGMAX DOES NOT MOVE — band 2's unrotated argmax was a tie at 36.2
        (idx 110 eff_kv 1.75, idx 116 eff_kv 2.53) and rotated it is idx 110 at 41.6
        vs 116 at 41.0, i.e. the winner was already a co-leader and the margin (0.6)
        is far inside the seed noise of 53. The operational conclusion of 61 — enable
        --kv_rotate at deployment, keep the picks, skip the ~37 GPU-h search re-run —
        rests only on these two and stands.
        DOES NOT SURVIVE: the single-peaked dose curve of 61(c) (band 2 is a noisy
        flat ~+5.5 with one +9.1) and the front-compression of 61(b) (band 2 spread
        13.7 -> 15.2, slightly wider). Both amended above.
    (b) THE K/V DECOMPOSITION IS ARCH-DEPENDENT, AND IT IS NOT THE "KEYS" STORY.
          idx  eff_k eff_v |  base  K-only V-only  both |   dK    dV   dKV  dK+dV
           71   1.97  1.26 |  43.8   53.0   49.4  57.6 | +9.2  +5.5 +13.7  +14.7
           90   1.67  1.12 |  26.8   33.8   31.0  39.3 | +7.0  +4.2 +12.5  +11.2
           73   2.94  1.55 |  61.0   62.6   64.3  64.5 | +1.6  +3.3  +3.5   +4.9
        [SEE 65(b): all measured at seed 0; the K-V gaps (3.7/2.8/1.7 pts) are inside
        the +-2.6 pt resolution of a single-seed paired delta, so the ARCH-DEPENDENCE
        below is UNPROVEN. What survives is only 'both >= either single'.]
        V-only carries 40-94% of the gain and on idx 73 it BEATS K-only. The
        literature prior (KVQuant 2401.18079, RotateKV 2501.16383, KVTuner: keys hold
        the outlier channels, keys deserve the bits) does not transfer to "rotation
        only needs to touch K" in our setup. The two parts are roughly additive
        (dK+dV vs dKV: 14.7/13.7, 11.2/12.5, 4.9/3.5).
    (c) THE 7-SECOND PROXY PREDICTS WHICH TENSOR TO ROTATE, on all three archs:
        it ranks K-only below V-only exactly when RULER does (71: K -4.1% vs V -2.0%;
        90: -2.7 vs -0.8; 73: -1.0 vs -1.4). It still cannot predict the SIZE of the
        RULER gain (51), but the CHOICE is free. NOTE this is MECHANISM, not a
        deployment rule: rotating BOTH dominates either single on all three archs
        (57.6 vs 53.0/49.4; 39.3 vs 33.8/31.0; 64.5 vs 62.6/64.3), so in practice
        just rotate both. The per-tensor choice would only matter if one rotation
        had to be dropped for kernel cost.
        NOT explained by which tensor is quantised harder: V has fewer effective bits
        on all three archs, yet K-only wins on two of them.
    (d) METHOD BUG WORTH REMEMBERING. The first attempt at this ablation passed the
        setting as $KV_ROTATE_PARTS. correlation_eval.sh runs the eval INSIDE docker
        and only -e vars cross that boundary, so all six runs silently ran full
        rotation; every job logged parts=kv. On RULER alone the three "K-only" cells
        matched full rotation to 0.1 and read as a clean "V is dead weight" result —
        the OPPOSITE of the truth in (b). It was caught only because the continuous
        proxy was byte-identical across k/v/kv, which is impossible if the switch
        works. It is now --kv_rotate_parts on correlation.py and post_search.py,
        threaded through both sbatch scripts. Lesson: for any A/B, check a CONTINUOUS
        quantity as well as the coarse target; identical accuracy can mean identical
        computation. The invalid dirs m_rot_k / m_rot_v are container-owned and could
        not be renamed; the valid ones are m_rot_konly / m_rot_vonly.

61. ROTATION DOES NOT MOVE THE IN-BOX OPTIMUM — IT COMPRESSES THE FRONT AND
    HALVES THE COST OF A BAD PICK. (2026-09-23; the test finding 60(a) called for.
    8 pool archs in ONE iso-memory slice, 4.43-4.49 GB, spanning eff_kv 1.23-2.83,
    measured with --kv_rotate into <pool>/m_rot, jobs 987920-987927; unrotated RULER
    and proxy from the pool root; m_rot also re-measured the proxy under rotation.)
      idx    GB  wbits eff_kv | RULER base   rot  delta | proxy base   rot     d%
      109  4.47  2.86   1.23        24.9    34.9  +10.0     1.3945  1.3206   -5.3
       90  4.43  2.79   1.40        26.8    39.3  +12.5     1.3535  1.2807   -5.4
       71  4.47  2.81   1.61        43.8    57.6  +13.7     1.1345  1.0780   -5.0
       68  4.47  2.78   1.75        53.3    60.5   +7.2     1.1790  1.1514   -2.3
       72  4.46  2.73   2.03        54.6    60.3   +5.7     1.1615  1.1244   -3.2
       73  4.47  2.71   2.24        61.0    64.5   +3.5     1.1488  1.1169   -2.8
       84  4.43  2.63   2.47        40.2    46.5   +6.3     1.1859  1.1746   -1.0
      102  4.43  2.57   2.83        47.7    48.2   +0.5     1.2270  1.2302   +0.3
    (a) THE ARGMAX IS UNCHANGED: idx 73 both ways (61.0 -> 64.5); tau(base, rotated)
        = +0.86 over the eight. So finding 60(a)'s inference from corr(gain, eff_kv)
        = -0.79 — that the optimum must move — is WRONG as stated. The gain is
        monotone in eff_kv (corr -0.85) yet not large enough at the low end to
        overturn the ordering. CONSEQUENCE: rotation is a POST-HOC PRIMITIVE. Enable
        --kv_rotate in post_search, keep the existing picks, and do NOT spend the
        ~37 GPU-h re-running the search with it on. That also means findings 52 / 56
        / 59 (allocation, direction, K-vs-V) are not invalidated by rotation.
    (b) [AMENDED 2026-09-23 by the band-2 replication, see 62] IN BAND 1 it also
        shrank the selection problem: in-box spread 36.1 -> 29.6, sd 12.1 -> 10.1,
        and the regret of the recommended proxy's own pick among these eight (it
        picks idx 71) fell 17.2 -> 6.9. THIS DOES NOT REPLICATE: in band 2 the spread
        went 13.7 -> 15.2 (slightly WIDER). Band 1 happened to contain badly damaged
        low-KV archs that rotation rescued; band 2 did not. Do not quote the
        compression as a property of rotation.
    (c) [AMENDED 2026-09-23, see 62: does not replicate in band 2]
        IN BAND 1 the gain is single-peaked in KV bits, not monotone to the floor:
        +10.0 / +12.5 / +13.7 / +7.2 / +5.7 / +3.5 / +6.3 / +0.5 across eff_kv
        1.23 -> 2.83. It peaks at eff_kv ~1.6 and falls off BELOW that, because at
        eff_kv <= 1.4 the binding failure is the collapsed decoder (58 / 60: 24% of
        generations are degenerate loops at 4.17 GB), which rotation does not repair.
        idx 84 (+6.3) breaks the monotone tail: it is the lowest-wbits arch in the
        slice (2.63), so its damage is weight-side and rotation cannot address it.
    (d) MEASURING THE PROXY UNDER ROTATION IS NOT WORTH IT. The rotated proxy is
        uniformly 0-5% lower (it moves most on exactly the archs rotation helps, -5.3
        / -5.4 / -5.0 at the low end) but the RANKING is unchanged: tau(proxy, target)
        = +0.64 for base/base, base/rotated AND rotated/rotated, and both proxies pick
        idx 71. So the search may keep using unrotated metric values even when the
        deployment rotates — one less thing to keep in sync.
    CAVEAT: one memory slice, eight archs, one seed. The argmax margin (73 over 68) is
    4.0 points rotated, inside the ~5-point single-seed spread of 53, so "the optimum
    does not move" is supported for this slice but should be repeated in a second band
    (4.2-4.35 GB, where 60 saw +6.0) before it is treated as general.

60. KV ROTATION ON THE DEPLOYED FRONT: +4.9 WHERE IT MATTERS, AND IT SUBSTITUTES
    FOR KV BITS — SO THE SEARCH ITSELF MUST BE RE-RUN WITH IT ON. (2026-09-23;
    the 10-budget test finding 51 asked for. post_search jobs 987662-987671 with the
    new --kv_rotate flag, NSGA3 / gov_margin_pp128_s32_chat archive 2609190520, same
    budgets, same prompts, no re-rank. Every cell verified to deploy the SAME arch as
    its unrotated run by per-layer W/K/V bits — the meta hash now records kv_rotate so
    hashes necessarily differ. COMPLETE, 10/10.)
      budget   base   rot   delta    unsure b/r    repeat b/r    RULER min
       4.17    12.7   14.9   +2.2    40.2/39.8    24.0/23.8       41.2
       4.35    46.6   52.6   +6.0    26.8/23.8     8.0/6.0        31.3
       4.53    57.5   65.4   +7.9    26.9/21.2     6.8/5.1        30.8
       4.71    82.9   83.7   +0.8     8.2/ 6.5     0.2/0.2        24.7
       4.89    87.3   87.9   +0.6     5.1/ 5.2     0.2/0.0        25.3
       5.07    89.5   89.7   +0.2     4.3/ 4.5     0.2/0.2        24.8
       5.24    89.4   89.6   +0.2     4.3/ 4.3     0.3/0.3        24.9
       5.42    91.6   91.7   +0.1     4.0/ 4.0     0.0/0.2        24.4
       5.60    90.5   91.5   +0.9     5.8/ 4.8     0.0/0.0        23.9
       5.78    92.9   92.2   -0.7     3.7/ 3.8     0.0/0.0        23.8
      mean +1.83 over 10; LOW (<4.72 GB) +4.22, HIGH +0.24. Wall time unchanged
      (23.8-41.2 min, tracking the arch's own decode length, not rotation), memory
      unchanged. The 4.17 GB cell is 51's broken regime (idx 189): 24% of its
      generations are degenerate loops with or without rotation and it gains only
      +2.2 — rotation repairs retrieval, not a collapsed decoder.
    (a) THE GAIN IS NOT UNIFORM: corr(gain, eff_kv of the pick) = -0.79,
        corr(gain, budget) = -0.77. Rotation gives back precisely what a KV-starved
        arch lost. That is the decisive number: under rotation a KV bit is worth LESS,
        so the optimal W/KV allocation moves, and the current picks were chosen under
        the no-rotation trade-off. Rotation is therefore NOT a free post-hoc bolt-on
        at the low budgets — the search must be re-run with it enabled (as 51 said,
        it must match between search and post_search like attn_sink).
    (b) THE MECHANISM IS THE ONE FINDING 58 IDENTIFIED. The buckets that move are
        wrong-and-unsure (26.9 -> 21.2 at 4.53) and degeneration (6.8 -> 5.1); mean
        token logprob rises (-0.34 -> -0.28). Above 4.7 GB nothing moves because
        nothing is broken there.
    (c) IT REPAIRS THE NSGA3 ARM'S WORST CELL. 51 noted NSGA3-margin loses 4.53 GB to
        MCKP+rerank by 14 points (57.5 vs 71.4); with rotation it is 65.4, closing
        most of that gap without changing the objective or the search.
    (d) SCALE CHECK, against the metric work: the whole objective redesign bought
        +6.2 mean / +7.9 low-band (57); rotation buys +1.8 mean / +4.9 low-band on
        top of it, for one flag and no memory. With ~5 pts of single-seed spread (53)
        neither number is safe alone, but the two are independent interventions and
        the low-band effects add.
    NEXT (in cost order): (i) re-run the NSGA3 search with --kv_rotate on both sides
    at 4.1-5.0 GB, 3 seeds — this is the first campaign where the space, not the
    ranker, is being changed; (ii) check whether the proxy measured UNDER rotation
    ranks archs better (7.4 s/arch either way, so it is free to try); (iii) the
    literature says our plain post-RoPE Hadamard is the weakest form: RotateKV
    (IJCAI 2025, pre-RoPE grouped-head + channel reorder) and OSCAR (2605.17757,
    attention-aware PCA basis, Qwen3-8B RULER-NIAH@16K 19 -> 94 at INT2) both report
    much larger gains, so the +4.9 here is a lower bound on what the basis can give.

59. K-vs-V ASYMMETRY: THE POOL REWARDS IT, THE PROXIES OVER-WEIGHT IT, AND
    CORRECTING THAT DOES NOT SURVIVE A HELD-OUT TEST. (2026-09-23; both pools, 200
    labelled archs each; scratch kv_asymmetry / kv_split_proxy / split_correction.py)
    Motivated by the KV literature, which says keys deserve more bits than values:
    AsymKV (2410.13212), "Quantize What Counts" (2502.15075: ||W_K|| > ||W_V||, K4V2
    keeps 98% of K4V4), KVTuner (ICML 2025: 8->4->2-bit key error x13.9 / x4.6).
    (a) IT IS TRUE HERE. In-box rank regression on standardised (wbits, eff_kv,
        eff_k - eff_v), coefficient per in-box sd:
                         W     eff_kv   (eff_k - eff_v)   R2
          Llama RULER   2.02    2.32         1.07        0.30
          Qwen  RULER   0.30    2.30         0.71        0.67
        So at fixed memory AND fixed total KV bits, moving bits from V to K is worth
        about half (Llama) / a third (Qwen) of what raising total KV is worth. On
        Llama it peaks in the 4.19-4.49 GB bands (coef +2.6), the bands where the
        search is weakest. Best-in-window archs carry kbits-vbits +0.54 vs +0.36 for
        the rest (Llama); pool means kbits 2.80 / vbits 2.41, eff_k 2.34 / eff_v 1.55.
        Qwen shows the same sign but flat across bands (+1.6 lowest band, +0.25 top).
    (b) THE PROXIES ALREADY OVER-WEIGHT IT — the opposite of finding 15's eff_kvbits
        story. Ratio (split coefficient / eff_kv coefficient), RULER first:
          Llama  RULER 0.46 | gov_margin_pp128_s32_chat 0.75 | gov_jsd_pp128_s32 0.80
                 | gov_margin_pp512_s128 0.89 | wt2_jsd_pp128_s32 0.60 | d4L 0.64
          Qwen   RULER 0.31 | gov_margin_pp512_s128_chat 0.20 | gov_jsd_pp128_s128 0.25
                 | gov_margin_pp128_s32 0.26 | wt2_jsd_pp128_s32 0.75
        Llama's recommended metric over-weights the split by 63%; Qwen's slightly
        under-weights it. A teacher-student loss on the answer window is evidently
        more sensitive to key damage than RULER is.
    (c) CORRECTING IT DOES NOT PAY. Shrink the split component of the in-box score by
        lambda (lambda=0 = raw proxy), fit lambda on one half of the archs and score
        the other (halves alternate in memory order, windows built inside each half,
        disjoint archs):
          Llama  A->B lambda=-0.4 -> held-out -0.05 | B->A lambda=+0.1 -> +0.89
          Qwen   A->B lambda=-0.6 -> held-out +0.76 | B->A lambda=+1.2 -> -0.58
        The fitted lambda flips sign between halves on both models and the held-out
        deltas average +0.4 / +0.1 with |delta| <= 0.9 — noise. The in-sample curve is
        flat (best +0.7 on Llama, +0.4 on Qwen). Same verdict as the direction fixes
        in 52(e): the coefficient is measurably wrong, the PICK is not sensitive to it.
    TAKEAWAY: the K/V split is a real property of the target, it is not a free prior
    (unlike eff_kvbits in 15), and it is one more piece of evidence that the ranker is
    at its ceiling. Spend the GPU on the SPACE (rotation as a primitive, per-head /
    per-RoPE-block key bits) rather than on further metric surgery.

58. WHAT THE NEW OBJECTIVE ACTUALLY BUYS, READ OFF THE GENERATIONS (Llama @16384,
    the cell tests/ruler_failure_analysis.py could not cover). (2026-09-23; 107
    post_search RULER runs x 650 generations, per_example_s0.jsonl: prediction,
    generated_tokens, per-token top-5 logprobs; scratch index_runs/failure_modes.py.
    The grid reproduces every aggregate in 53/57 exactly, so the dumps are the same
    runs.) Failure taxonomy per graded item, % of ALL 650 items; "unsure" = wrong with
    mean chosen-token logprob < -0.10 nats, "confident" = wrong at >= -0.10.
      LOW BUDGETS 4.17-4.71 GB (where the metric decides), NSGA3 arm
                         acc   gen_tok  at_cap  logp  logp_bad  repeat  unsure
        old wt2 JSD     38.7    37.4     15.1   -0.47   -0.55    11.3    39.2
        new gov margin  49.9    38.0     15.5   -0.37   -0.43     9.7    25.5
      The +11.3 accuracy is almost entirely the "unsure" bucket collapsing (-13.7):
      the new pick is not merely right more often, it is CONFIDENT more often
      (mean logprob on wrong rows -0.55 -> -0.43). Degeneration also falls (repeat
      11.3 -> 9.7) while generation length and truncation are unchanged, i.e. the
      old pick was not rambling more - it was retrieving less and knowing it.
      Per task at low budgets (new - old): single_3 +35.5, multikey_3 +23.0,
      vt +19.6, fwe +14.3, multiquery +12.2, multivalue +10.6, single_1 +6.5,
      cwe +6.2, qa_squad -1.0. The gain is exactly the hard-retrieval set, which is
      the set finding 51 says KV rotation also fixes (single_3 14->48, multikey_1
      40->72, multiquery 28->58 on idx 78) - metric and rotation attack the same
      residual failure from different sides, so they should compose.
    NEGATIVE / LIMITS OF THIS DATA:
    (a) These 107 runs are PICKS, not a designed sweep: at a given memory they span
        a narrow (W, KV) range (in-sample corr(W,KV | memory) = -0.58). Partial
        correlations of any failure mode with wbits or eff_kv, controlling for a
        quadratic in memory, never exceed |0.29| (acc +0.18 W / +0.05 KV; confident
        -0.02 W / -0.16 KV). DO NOT attribute failure modes to an axis from pick
        data - that needs the labelled pool, where ruler_failure_analysis.py already
        did it at 32K/64K.
    (b) 13-17% of all items are scored < 1 while containing a gold reference: those
        are the partial-credit multi-reference tasks (string_match_all), not a
        scoring bug - consistent with ruler_failure_analysis finding D (format-miss
        ~0.1%).
    (c) At >= 5.3 GB every bucket is within +-1.4 pts between objectives: the
        deployment end is saturated and no proxy work can be read off it.

57. END-TO-END, ALL THREE ARMS ON LLAMA: THE NEW OBJECTIVE'S GAIN IS SPECIFIC TO THE
    NSGA3 ARM. (2026-09-21; post_search RULER@16K of the deployed AWQ pick per budget,
    gov_margin_pp128_s32_chat searches 2609200549 (PSI, job 971474, 40.0 h) and
    2609200551 (joint, job 971475, 37.6 h), no re-rank; old = wt2 JSD, protocol as
    noted; budgets 4.17..5.78 GB)
                        4.17  4.35  4.53  4.71  4.89  5.07  5.24  5.42  5.60  5.78   mean
      NSGA3 old s32     11.3  29.9  52.0  61.5  75.8  85.1  87.9  91.2  91.0  92.9   67.9
      NSGA3 new         12.7  46.6  57.5  82.9  87.3  89.5  89.4  91.6  90.5  92.9   74.1  (+6.2, 8/10)
      PSI   old s32     12.6  35.6  69.1  76.3  85.3  86.4  88.2  91.8  90.9  92.1   72.8
      PSI   new         18.1  34.6  61.1  79.3  85.7  87.1  89.8  90.6  91.2     -   70.8  (+0.1 on 9, 5/9)
      joint old pp512    6.0  36.1  64.7  76.5  84.2  88.3  89.9  91.4  92.1  93.2   72.2
      joint new         18.5  31.9  58.4  80.0  85.5  87.1  89.2  90.0     -     -   67.6  (+0.4 on 8, 5/8)
    The PSI archive has no arch at 5.78 GB and the joint archive none at 5.60/5.78 GB
    (post_search: "no arch satisfies the COMP_OBJ range", archive max 6.138e9 B), so
    those budgets are missing, not failed. Per band (low < 4.7 / mid / high >= 5.3):
    NSGA3 +7.9 / +9.7 / -0.1; PSI -1.2 / +1.4 / -0.4; joint +0.7 / +0.7 / -1.4.
    Reading: with one seed per arm and ~5 pts run-to-run spread (53), the only arm
    whose gain exceeds the noise is NSGA3, the arm that scores the joint space with
    the measured proxy; the two predictor-driven arms (PSI: per-axis + predictor,
    joint: predictor-driven recombination) end where they started. Consistent with
    the survey's search-side reading (SJ/ppt/260921/survey_related_work_260921.md):
    a better objective only helps where the search actually measures it. Next, per
    plan: 3 seeds on NSGA3, budget window 4.1-5.0 GB, no re-evaluation of elites.

56. THE MECHANISM BEHIND 55: EACH COMPONENT CHANGES HOW MUCH KV-CAUSED DAMAGE THE
    PROXY SEES; W-CAUSED DAMAGE IS INVARIANT. (2026-09-21; both full pools) Pool-wide
    regression of log-loss on (wbits, eff_kvbits) gives the loss growth per lost W bit
    and per lost KV bit; KV share = KV slope / (W slope + KV slope). The same regression
    of RULER gives its own split: Llama +48.5 pts/W bit, +12.3/KV bit (KV share 0.20);
    Qwen +28.5 / +13.3 (0.32).
      Llama              dlogL/dW  dlogL/dKV  KV share      Qwen   dlogL/dW  dlogL/dKV  share
      ctx 2K/4K/8K/16K   -1.56..-1.54  -0.21/-0.24/-0.29/-0.31  .12/.13/.16/.17   -1.39..-1.17  -0.27..-0.31  .16/.18/.18/.21
      chat off/on (8K)   -1.55/-1.38   -0.29/-0.32   .16/.19                       -1.37/-1.23   -0.30/-0.30   .18/.19
      stride 32/64/128   -1.38/-1.30/-1.17  -0.32/-0.39/-0.53  .19/.23/.31          -1.23/-1.16/-1.06  -0.30/-0.36/-0.48  .19/.23/.31
      corpus wt2/gov     -0.73/-0.70   -0.26/-0.33   .26/.32                       -0.59/-0.61   -0.24/-0.34   .29/.36
      loss JSD/CE/mgn    share .31/.30/.31 (CE R2 0.60, noisy)                     .31/.40/.35 (CE R2 0.51)
      docs 8/32/128      share .31/.31/.31                                         .31/.32/.32
    Reading: (a) CONTEXT LENGTH - the W slope is flat from 2K to 16K, the KV slope grows
    by ~50%: W damage is per token and independent of the context, KV damage
    accumulates over the quantised keys the answer attends to. A 2K metric therefore
    under-weights KV (share 0.12 vs RULER 0.20 on Llama). (b) CHAT - the W slope drops
    (-1.55 -> -1.38), the KV slope does not: as a reply inside an assistant turn the
    answer is built from the document rather than continued locally, so less of the
    loss is weight damage; the share lands on RULER's 0.20 (0.19). (c) STRIDE 128 - the
    KV slope grows by 65% (-0.32 -> -0.53): the answer attends to its own quantised keys
    (52b), adding local-attention damage; share 0.19 -> 0.31, which overshoots Llama's
    0.20 and lands on Qwen's 0.32 - the whole model difference in one number. (d) CORPUS
    - gov raises only the KV slope (-0.26 -> -0.33 / -0.24 -> -0.34): long documents
    need more of the context than short wt2 articles. (e) LOSS and DOCUMENTS leave both
    slopes and the share unchanged: they change how the damage is measured (noise), not
    what is measured, which is why they move the pick < 1 pt. The metric whose share is
    nearest RULER's is the winner on each model: Llama stride-32 chat 16K (0.17-0.19 vs
    0.20), Qwen stride-128 gov margin (0.31-0.36 vs 0.32). Deck slides 4-5 (figs
    damage_method, kv_share).

55. WHY A METRIC COMPONENT MATTERS: IT TURNS THE IN-BOX W/KV DIRECTION. (2026-09-21;
    both full pools, the 19 metric levels of the one-factor ladders of deck slide 3
    (SJ/ppt/260921); low three bands) Each level is summarised by (i) its in-box DIRECTION, the
    angle of the rank regression of the score on standardised (wbits, eff_kvbits) inside
    the iso-memory windows (0 = ranks by W only, 90 = by KV only), and (ii) its RESIDUAL
    AGREEMENT, the Spearman between what is left of its in-box ranks and of RULER's after
    both are stripped of that direction (the per-layer-allocation information). RULER's
    own direction: Llama 44 deg, Qwen 66 deg.
      Llama (pick = RULER of the pick, low 3 bands; best 29.2)
        context 2K -> 4K -> 8K -> 16K : angle 34 -> 37 -> 40 -> 41, resid 0.47 -> 0.69, pick 22.7 -> 26.4
        chat off -> on (8K)            : angle 40 -> 44 (= RULER), resid 0.64 -> 0.75, pick 25.8 -> 27.5
        stride 32 -> 64 -> 128         : angle 44 -> 45 -> 49 (away), resid 0.75 -> 0.61, pick 27.5 -> 26.8
        corpus wt2 -> gov (pp512_s128) : angle 47 -> 48, pick 27.2 -> 26.8
        window / loss / docs           : angle 48-50, pick 26.7-27.3 (all within 0.6)
      Qwen (best 62.3)
        context 2K -> 16K              : angle 43 -> 52, pick 58.5 -> 59.4
        chat off -> on                 : angle 48 -> 50, resid 0.49 -> 0.44, pick 59.0 -> 58.9
        stride 32 -> 64 -> 128         : angle 50 -> 53 -> 58 (toward 66), R2 0.28 -> 0.53, pick 58.9 -> 60.5
        corpus wt2 -> gov              : angle 61 -> 64, pick 60.7 -> 61.3
        loss JSD -> margin             : angle 58 -> 62, pick 60.5 -> 60.4 (tau 0.65 -> 0.69)
        docs 8 -> 128                  : angle 58 -> 59, resid 0.49 -> 0.58, pick 60.5 -> 60.9
    Across the 19 levels, Spearman(pick, -|angle - RULER angle|) = +0.78 (Llama) / +0.84
    (Qwen); Spearman(pick, residual agreement) = +0.60 / +0.78; in-box tau tracks the
    direction at 0.93 / 0.92. So the components that matter (deck slide 3) are
    exactly the ones that move the direction by >= 4 deg TOWARD RULER's: context length
    (+7 / +9 deg) and chat (+4, Llama) and stride (+8, Qwen) and corpus (+3, Qwen);
    window, loss and documents move it <= 3 deg and the pick < 1 pt. The per-model
    difference is then only that RULER's own direction differs (52a): stride 128 turns
    the metric toward KV, which is toward RULER on Qwen and away from it on Llama, where
    it also loses residual agreement (0.75 -> 0.61). Mechanisms: a short context
    under-represents the damage from quantised keys (metric at 2K leans to W, 34 deg);
    the chat template puts the answer in an assistant turn as RULER does; stride 128
    adds the answer's own quantised keys (52b); gov documents are long, wt2 short.
    Deck slide 4 (fig why_components) shows the 2 x 4 ladders.

54. DOCUMENTS CAN BE CHOSEN WITHOUT RULER LABELS. (2026-09-21; Llama pool, 32-document
    stride-32 dump gov_tok_pp128_s32_chat_n32, margin loss per document) A label-free
    score per document — its leave-one-out CONSENSUS, the in-box Kendall tau between
    the document's own loss and the mean loss of the other 31 — ranks the 32 documents
    almost like the RULER-based tau does (Spearman 0.88 across documents; in-box
    spread / total spread of the log-loss: 0.71; mean loss level: 0.15, i.e. hard
    documents are not the informative ones). Pick accuracy per band (RULER of the
    pick, 5 bands low->high, this dump's arch subset):
      best in window                       7.8  33.0  51.3  74.8  88.2
      all 32                               7.6  30.3  49.3  73.8  88.1
      4 chosen with RULER (12,2,29,27)     7.6  31.6  49.6  73.9  88.0
      greedy-4 by consensus, no labels     7.5  30.3  48.7  73.8  88.2   (docs 7,27,0,30)
      top-4 by consensus, no labels        7.6  29.9  48.8  73.6  87.6
    So the label-free choice is within ~1 pt of the RULER-guided choice in every band
    and equals all-32 — the cost halving of finding 46 does not need a labelled pool.
    Contrast with 50: the IRT information score (difficulty-quartile quota, rank-1
    sensitivity / residual noise) was NOT better than random on Llama; consensus is
    a plain agreement-with-the-rest score and needs no difficulty model. Caveat: the
    consensus score and the pick accuracy are computed on the same archs (no RULER
    label is used, so this is document-side in-sample only); redo held-out over arch
    halves as in 50 before adopting. Together with 52(c) (the stride follows the
    model's KV-bits-per-W-bit) this leaves no component that needs RULER labels:
    context length and chat follow the target benchmark; answer window, loss and
    corpus each move the pick < 1 pt.
    [2026-09-24, SEE 74(d): the label-free consensus choice FAILS held out over arch
    halves (tau 0.729 vs 0.735 for 8 docs); the no-labels conclusion above is withdrawn.]

53. CORRECTION TO 48/51: THE "OLD" ARMS EXIST UNDER TWO wt2-JSD PROTOCOLS, AND
    THE COMPARISON HAD MIXED THEM. (2026-09-21) The post_search logs hold RULER@16K
    for the wt2 objective under BOTH answer protocols (chat template in both; neither
    is full-sequence JSD): pp128_s32 (2026-09-04 campaign) and pp512_s128 (2026-09-12).
    e2e_compare.py keyed arms by (corpus, arm) only, so its "old" row was pp128_s32 for
    MCKP/NSGA3/PSI and pp512_s128 for joint. Per protocol, mean RULER over the 10 budgets:
                       MCKP   NSGA3   PSI    joint
      wt2 pp128_s32    73.1   67.9    72.8    -
      wt2 pp512_s128   68.2   72.7    70.8   72.2
      gov margin       75.7*  74.1    (run)  (run)      * + measured top-5 re-rank
    So the NSGA3 gain in 51 is +6.2 against one old run and +1.4 against the other, and
    the two old runs disagree with each other by 4.8 (MCKP: 73.1 vs 68.2, the opposite
    sign) — with ONE search seed per arm, run-to-run spread of ~5 points on the mean is
    the yardstick against which the end-to-end deltas must be read. The consistent
    part: the new objective is >= the better old run at 6/10 (NSGA3) and 8/10 (MCKP)
    budgets, and its picks are above both old runs in the 4.7-5.1 GB mid band in every
    arm. e2e_compare.py now keys by protocol; the deck (SJ/ppt/260921) shows both old runs.

52. WHY THE BEST METRIC DIFFERS BY MODEL (Llama gov_margin_pp128_s32_chat vs Qwen
    gov_margin_pp512_s128_chat). (2026-09-20; scratch why_models_differ / why_angles /
    why_features / why_chunks / why_direction_fix, full pools, 200 archs each)
    (a) THE IN-BOX DECISION IS A DIFFERENT DECISION. Memory: Llama 0.813 GB/W-bit,
    0.125 GB/KV-bit (6.5 KV bits per W bit at iso-memory); Qwen 0.760 / 0.055 (13.9).
    Pooled in-box OLS of RULER on (wbits, eff_kvbits): Llama +32 pts/W-bit, +11/KV-bit;
    Qwen +19, +12. In-box RULER variance share W:KV = 11:50 (Llama), 1.5:72 (Qwen).
    Rank-based in-box direction (0 = pure W, 90 = pure KV, in-box-sd plane), per band
    low->high: Llama 28/45/50/59/71 (all 55); Qwen 58/71/65/90/98 (all 82; in the top
    two Qwen bands W has NO in-box effect). RULER prefers the KV-heavier arch in 73%
    of Llama trade pairs (|dR|>=2.5) vs 92% on Qwen.
    (b) THE TWO PROTOCOLS DIFFER IN ONE MECHANICAL THING: whether the answer tokens
    attend to their OWN K already quantised. KIVICache._update_stride quantises K in
    full residual_length blocks (K residual = len % 128, V residual = last 128), so a
    128-token stride is quantised BEFORE its own attention; 32-token strides keep
    32/64/96 recent K in FP for chunks 1-3 and 0 for chunk 4. Quantising the local K
    rotates the metric toward KV by ~10 deg on both models (s32 -> 512s128: Llama 53
    -> 64, Qwen 66 -> 74) and makes it more linear in aggregate bits (R2 ~0.9 vs
    ~0.75). The chunk-4 slice of the Qwen s32 dump (the only chunk with fully quantised
    K) is by itself the best slice: front 0.40 vs 1.05 all-chunks; bands 1-3 0.76/
    0.40/0.45 vs 1.9-4.1 for chunks 1-3. On Llama chunk 4 is not special.
    (c) EACH MODEL GETS THE PROTOCOL WHOSE DIRECTION LANDS ON ITS RULER. Llama 55 <-
    s32 53 (closest in every band); s128 64 overshoots and, in the decisive 4.35-4.49
    band (regret 4.65 vs 2.23), penalises 2-bit-K-heavy archs RULER accepts when W is
    higher: box 4.43-4.47 GB s128 picks W2.63/K3.12/V1.82 (40.2) over W2.73/K2.69/
    V1.38 with 34% 2-bit K (56.1), which s32 picks. Qwen 82 <- 512s128 74; s32 66
    undershoots and in every low-band box picks the W-heavier/KV-lighter arch, -3..-7
    pts each (e.g. W2.54/K2.97/V1.72 60.1 vs W2.41/K3.86/V3.37 63.3). No protocol
    reaches Qwen's 90-98 in the top bands: all proxies still under-price KV there
    (residual 0.2-0.5 pts).
    (d) FEATURE LEVEL (in-box rank ~ standardised wbits/kbits/vbits/K2frac/V2frac/
    W2frac): on Qwen the s32 protocol is BLIND to 2-bit V layers (V2frac coef ~0 vs
    RULER -1.3 in band 2) and over-rewards W (+1.0 vs -0.4); 512s128 sees the V
    penalty (-1.0). On Llama the s128 protocols over-penalise W damage in the dead
    band (wbits coef sign flips, W2frac 2.5x RULER's) and 2-bit K in the mid band.
    (e) DIRECTION IS NOT THE WHOLE STORY ON LLAMA. Substituting RULER's own in-box
    W/KV direction for each metric's (keeping the metric residual) leaves Llama band-3
    regret unchanged (4.65 -> 4.65) and a bits-only ranking is catastrophic there
    (13 pts; RULER R2 on bits 0.24): those boxes are decided by per-layer allocation,
    and s32's edge is per-layer verdicts. On Qwen direction explains about half of
    s32's excess (2.63 -> 2.11 with RULER's direction; winner 1.01).
    (f) PER TASK: Llama s32 wins on fwe/qa_squad/qa_hotpot/multiquery (+0.09/+0.11/
    +0.13/+0.07 in-box tau), s128 on niah_single_3 (+0.05); on Qwen 512s128 is higher
    on nearly every task (single_3 +0.12, multiquery +0.08, vt +0.05).
    => "Optimal metric" = (model's in-box W/KV direction, set by KV memory cost and
    W-sensitivity) x (protocol's KV loading, set by whether local K is quantised). It
    is not a corpus or loss property: the loss (margin) and corpus (gov, chat) are the
    same on both models; only the answer protocol flips.

51. KV HADAMARD ROTATION, FIRST MEASUREMENT: +14 RULER POINTS AT ZERO COST ON A
    TRANSITION-BAND ARCH. (2026-09-20, Llama idx 78, 4.45 GB, wbits 2.80 kvbits 2.33
    kvdim 82, AWQ deployment, model/kv_rotation.py, same prompts, m_base vs m_rot)

      condition   gov_margin (s/arch)   gov_jsd (s/arch)   RULER@16K   RULER wall
      base        1.2141  (7.5 s)       0.1542 (7.5 s)     36.0        32.6 min
      rotated     1.1959  (7.4 s)       0.1473 (7.4 s)     50.3        29.3 min
    Per task base -> rotated: single_3 14->48, multikey_1 40->72, multiquery 28->58,
    multivalue 32->51, fwe 47->61, qa_squad 46->60, single_1 82->94, single_2 78->86,
    multikey_2 26->36, vt 29->36, hotpot 42->46, cwe 5->7, multikey_3 0->0. No task
    lost. The baseline reproduces the pool label exactly (36.0), so the +14.3 is
    rotation alone.
    COST: metric time unchanged (7.5 -> 7.4 s); RULER wall time unchanged (the
    fake-quant form rotates and un-rotates around every quantisation, so this is the
    UPPER bound on the deployed cost). Memory: none.
    THE PROXY BARELY MOVES: margin -1.5%, JSD -4.5% for +14 RULER points — the
    calibration metrics do not see most of what rotation fixes (retrieval over the
    quantised prefix), so a search on them cannot value rotation; it must be a fixed
    primitive (like the sink), not something the metric is trusted to trade off.
    idx 162 (4.35 GB, wbits 2.73, kvbits 2.26, kvdim 64 = prune 64, the case the
    earlier ThinK-interaction test called antagonistic): margin 1.5456 -> 1.4482
    (-6.3%), RULER 24.1 -> 31.0 (+6.9). It does NOT lose; the gain is half of idx 78's,
    consistent with rotation having less to fix once 64 of 128 channels are pruned.
    ALL FOUR (2026-09-20 10:52), base -> rotated, RULER@16K (wall min):
      idx 189  4.10 GB  bottom band     1.0 -> 0.5  (-0.5)   51 -> 53 min   (broken either way)
      idx 162  4.35 GB  prune 64       24.1 -> 31.0 (+6.9)   37 -> 35
      idx  78  4.45 GB  transition     36.0 -> 50.3 (+14.4)  33 -> 29
      idx  31  5.20 GB  top band       77.6 -> 84.4 (+6.8)   26 -> 26
    Three gains out of three archs that work at all; the broken one stays broken. The
    metric moved 1-6% for 7-14 RULER points in every case. Wall time flat. Enough to
    go to the MCKP picks (10 budgets) and, if that holds, to make --kv_rotate a
    primitive of the search + post_search (must match between them, like attn_sink).

    END-TO-END, NSGA3 ARM COMPLETE (same search, same archive design, only the
    objective changed, no re-rank — this isolates the METRIC):
      budget GB       4.17  4.35  4.53  4.71  4.89  5.07  5.24  5.42  5.60  5.78  mean
      old wt2 JSD     11.3  29.9  52.0  61.5  75.8  85.1  87.9  91.2  91.0  92.9  67.9
      margin          12.7  46.6  57.5  82.9  87.3  89.5  89.4  91.6  90.5  92.9  74.1
    +6.2 mean, better at 8/10 (ties at the top). Per band: low +7.9, mid +9.7, high
    -0.1. Per task: multikey_3 +19, single_3 +16, vt +9, fwe +8, multiquery +7,
    multivalue +6, cwe +5. The metric is the cause of the low/mid-band gain; the top
    band is saturated under either objective. Against MCKP+rerank (75.7) NSGA3-margin
    (74.1) wins 4.35 / 4.71 GB and loses 4.53 GB by 14 — within the per-budget noise
    of single picks except 4.53.

50. IRT (amq/evaluation/build_irt16.py) DOCUMENT SELECTION ON OUR CORPUS: EFFICIENT,
    EFFECTIVE ONLY WHEN THE METRIC IS ALREADY ALIGNED. (2026-09-20)

    Recipe as in amq: J[a,i] per-doc loss, mu_i difficulty, centred rank-1 SVD ->
    sensitivity d_i and residual noise sigma_i, info_i = d_i^2/sigma_i^2, quota per
    mu-quartile, max info. Unsupervised w.r.t. the benchmark. On our 32-doc x ~195-arch
    matrices, band regret per band, HELD OUT over arch halves (select on A, score B):
      Llama margin  IRT-4  0.84 2.52 5.11 1.28 0.26 | random-4 0.84 2.20 3.14 1.27 0.19 | greedy-tau-4 0.42 1.43 1.57 0.51 0.25
      Llama JSD     IRT-4  1.01 2.87 2.19 1.74 0.21 | random   0.85 2.82 2.23 1.91 0.30 | greedy 0.73 2.43 1.51 1.06 0.27
      Qwen  margin  IRT-4  0.80 1.04 0.59 0.34 0.34 | random   1.47 1.49 0.74 0.69 0.39 | greedy 1.04 1.18 0.59 0.71 0.33
      Qwen  JSD     IRT-4  1.53 2.33 0.62 0.53 0.25 | random   1.41 1.88 0.45 0.61 0.30 | greedy 0.83 1.06 0.50 0.58 0.23
    corr(info_i, per-doc tau_i vs RULER): +0.38 / +0.30 / +0.39 / -0.18. "Discriminates
    archs reliably" and "agrees with the benchmark" are only weakly related on a PROXY
    corpus. Where the metric's W/KV loading already matches RULER (Qwen margin, 49) the
    two coincide and IRT beats both random and the supervised choice held out; where it
    does not (Llama margin: loading 0.36 vs RULER 0.56) IRT amplifies the metric's own
    bias — worse than random, one high-info document alone produced an 18-pt window.
    In amq the items were the TASK's own questions (gsm8k/mbpp), so discrimination was
    aligned by construction; that is the condition, not the method. Efficiency is real:
    it needs only a committee-x-doc loss matrix (every correlation campaign yields one),
    no labels, CPU refit. Constructive use here: IRT's noise model to DROP unreliable
    documents (sigma_i), a label-anchored criterion (tau) to CHOOSE among the rest, and
    no difficulty quota — the quota exists to keep the mean representative, which
    finding 43 showed is not what selection needs.

49. WHERE THE DEPLOYED PICKS STILL LOSE, AND WHY: W/KV PRICING AT LOW BUDGETS.
    (2026-09-20, Llama)

    (a) At 16K tokens KV precision is CHEAP in bytes. Pool fit: +1 eff_kv bit = 0.125 GB,
    +1 W bit = 0.81 GB; raising KV from 2 to 4 bits costs 0.25 GB = 0.31 W bits. The
    fixed part (embeddings, lm_head, fp16 residuals) is ~2.0 GB of every budget.
    (b) The MCKP+re-rank picks vs the best POOL arch within +-0.08 GB (RULER known):
        GB    pick wbits/effkv RULER | pool best RULER  wbits/effkv
        4.17  2.47 / 1.47   13.4   |  19.7            2.45 / 2.08
        4.35  2.66 / 1.65   42.7   |  48.7            2.58 / 2.29
        4.53  2.85 / 1.84   71.4   |  67.3            2.89 / 1.98
        4.71  3.07 / 1.87   78.9   |  78.4            2.88 / 3.40
        4.89+ ...           90.0+  |  <= 87.9         (pick wins every budget above)
    Above 4.5 GB the search finds archs better than anything in the labelled pool. At
    the two lowest budgets it loses ~6 pts to pool archs with ~0.5 MORE eff_kv bits at
    ~equal wbits: the pick sits on the W-heavy side of the exchange exactly where the
    band is a cliff.
    (c) The metric's W/KV LOADING explains it (in-box corr with t = KV-vs-W direction):
        RULER 0.557 | gov_margin_pp128_s32_chat 0.356 (picks -0.07 eff_kv vs RULER's best)
        gov_margin_pp512_s128_chat 0.636 (+0.19) | gov_ce_..._n128 0.511 | wt2_margin 0.518
        Qwen: RULER 0.747 | gov_margin_pp512_s128_chat 0.781 (matched) | s32 0.649
    The short-stride/short-window protocol under-prices KV (much of the answer window
    sits in KIVI's FP residual buffer), the 512/128 protocol over-prices it; per band
    they are complementary on Llama (s32 wins bands 1,3; pp512 wins band 2: 0.96 vs
    2.66). Held-out fixes tried and FAILED: global blend of the two (1.01 vs 1.04),
    explicit beta*t tilt (chosen beta = 0). A budget-dependent protocol (pp512 in the
    transition band, s32 elsewhere) is the remaining label-free option, but it would
    rest on ~8 windows per band; not adopted without a fresh pool.

48. FIRST END-TO-END RESULT: MARGIN METRIC + MEASURED RE-RANK BEATS THE OLD
    PIPELINE AT 9 OF 10 BUDGETS. (2026-09-20, Llama, RULER@16K, AWQ deployment)

    MCKP arm, same 10 memory budgets, same RULER prompts (prompt-set sha identical):
      budget GB        4.17  4.35  4.53  4.71  4.89  5.07  5.24  5.42  5.60  5.78  mean
      old: wt2_jsd_pp512_s128_chat, measured front
                        8.8  43.4  64.6  74.6  84.5  88.6  90.8  90.9  91.6  92.8  73.1
      new: gov_margin_pp128_s32_chat, predicted front + top-5 measured re-rank
                       13.4  42.7  71.4  78.9  90.0  90.4  90.7  92.7  92.9  93.8  75.7
    +2.6 mean; better at 9/10 budgets (loses 0.7 at 4.35 GB). Per band: low (<4.7 GB)
    +3.5, mid +2.9, high +1.4. Per task (mean over budgets): cwe +12, multikey_3 +8,
    vt +6, single_1 +4, qa_squad +3, multiquery +2; single_3 -2, the rest within +-1.
    The gains sit on the tasks the metric analysis said carry the in-band spread.
    For reference the other old arms: NSGA3 67.9, PSI 72.8, joint 72.2.
    CAVEATS: two things changed at once (metric AND predicted-front-plus-re-rank vs
    measured front), so this does not isolate the metric; one search seed each; per-arch
    RULER SE ~1.3 pts, so single-budget differences under ~2 are noise — the 9/10 and
    the per-band consistency are the evidence. The re-rank changed the pick at every
    budget it was checked on (predicted best != measured best).
    STILL TO COME on the same metric: NSGA3 baseline (962458, iter 465/500), PSI
    (971474) and joint (971475) launched with the kv4 W archive pinned — the
    dispatcher had SKIPPED them because the new kv3 W directory (finding 47a) was
    newer and won stage1_expr's glob; W_EXPR / EFF_KV_EXPR are env-overridable now.

    K vs V (pool, in-box): top-quartile archs in every memory box carry K bits - V bits
    of +0.57 (Llama) / +0.60 (Qwen) vs +0.22 / +0.32 in the bottom quartile, and prune
    K far less than V (15.6 vs 41.1 channels; Qwen 10.6 vs 28.0). RULER's in-box
    correlation with K bits is +0.57 / +0.77 and with K prune -0.60 / -0.83, i.e. the
    benchmark wants K protected. The metric already prices it (residual correlations
    all |r| < 0.19), so this is a fact about the search space, not the metric: the
    searches DO find K-heavy archs; a v_bits <= k_bits constraint would shrink the
    space without changing the optimum. Not pursued further.

47. WHAT THE JOINT W/KV SEARCH ACTUALLY DECIDES, AND TWO LEVERS IT DOES NOT PULL.
    (2026-09-20)

    (a) THE TRANSITION BAND IS A LOW-W, LOW-KV CORNER. Llama pool composition:
        3.98-4.19 GB  wbits 2.36  kvbits 2.43  eff_kv 1.64
        4.19-4.49     wbits 2.60  kvbits 2.59  eff_kv 1.94   <- where regret lives
        4.49-4.92     wbits 3.07  kvbits 2.65  eff_kv 1.99
        4.92-5.90     wbits 3.77  kvbits 2.78  eff_kv 2.23
    Top-quartile RULER archs in each band tilt to KV (transition: eff_kv 2.14 vs 1.94
    band mean; upper-mid 2.82 vs 1.99). Stage 1 measures the W axis with KV FIXED AT
    4 BITS (sbatch/actquant/search.sh, KV_BITS="4") — a context the deployed archs
    never occupy; and the KV axis with W at 4. The corner where additivity is known to
    break (corner err 0.22, MCKP worse below ~2.7 bits) is exactly the band that
    matters, and stage 1 never looks at it.
    LAUNCHED, THEN CANCELLED (2026-09-20): the same W-axis search at W_AXIS_KV_BITS=3
    (job 970873). It should not have been launched: the 20x20 W x KV grid pool
    (2607101617, 400 measured archs) already answers the question it was asking.
    The ORDER of the 20 W blocks is the same at every KV level — Spearman vs the
    cleanest KV block 0.992-1.000 (Kendall 0.958-1.000) for gov_jsd_pp512_s128,
    0.998-1.000 for wt2_jsd_pp512_s128 and gov_jsd_pp512_s32, all the way down to
    eff_kv 1.12; and the KV-block order is 0.98-0.99 stable across W levels. So the
    W front measured at KV=4 is the W front at KV=2.6: stage 1's context is
    irrelevant to what stage 2 gets to recombine, exactly as the split->joint theory
    (order from per-axis, values from joint measurement) says. The knob stays
    (harmless, default 4). Lesson: the project's own decomposition evidence was
    available offline and should have been checked before spending a 26 h search.

    (b) THE MEASURED RE-RANK WORKS, AND IS NOT FREE UNDER AWQ. post_search
    --rerank_metric on the predicted MCKP front (canary 966292, budget 4.64-4.69 GB):
    5 candidates measured at 577 s each (AWQ scale search dominates; seconds under
    HQQ), values 1.238-1.257, and the measured pick (arch 6310, predicted 5th) is NOT
    the predicted best (6191). So the additive front's top-1 was wrong at that budget
    and the re-rank corrected it. Cost per 10-budget post_search: ~50 x 9.6 min ~ 8
    GPU-h — still far below a gov-metric search, but 42's "50 evaluations" costing
    assumed HQQ builds. Remaining 9 MCKP budgets submitted with the same settings.

    (c) CHOSEN-DOCUMENT METRICS NOW MEASURABLE. Group option `doc_ids` (a subset of
    the n_sample documents, applied in precompute_groups; hashed into spec_sha8;
    refused by task_knobs until search.py has --doc_ids). Registered for Llama's
    choice: gov_{margin,jsd}_pp128_s32_chat_d4L (docs 12, 2, 29, 27) and _d2L (12, 2).
    Docs 12 and 2 are chosen in 38/40 and 33/40 half-pool draws; slots 3-4 are
    unstable (27/29/28 at 11-12 each). Canary job 970871 on idx 0; if it measures,
    the remaining 199 follow, and the dump-derived per-band claim of finding 46 is
    either confirmed or dropped.

46. FOUR CHOSEN DOCUMENTS, MEASURED: BETTER THAN EIGHT IN EVERY BAND AT HALF THE
    COST — FOR THE MARGIN LOSS ONLY. (2026-09-20, Llama, 195/200 archs measured)

    gov_margin_pp128_s32_chat with doc_ids [12, 2, 29, 27] (the 32-doc loader order),
    band regret per memory band (mean | worst window), front, in-box tau, s/arch:
                                  4.02-4.24  4.22-4.36  4.35-4.58  4.50-4.92  4.87-5.83  front  tau   s
      8 docs (current)            0.13|0.7   1.42|6.3   1.95|8.5   0.78|2.5   0.43|1.4   1.83  0.687  7.4
      4 chosen docs (_d4L)        0.09|0.5   0.87|2.4   1.18|8.5   0.78|2.5   0.14|0.9   1.54  0.775  3.5
      2 chosen docs (_d2L)        0.92|2.8   0.98|2.4   2.69|10.2  1.00|5.1   0.26|0.9   1.56  0.779  1.8
      wt2_margin_pp512_s128_chat  2.13|5.8   2.24|6.3   1.62|9.6   0.95|4.3   0.53|1.4   1.54  0.623  1.4
    The 4-doc metric is better or equal in all five bands, better on the front, and
    higher tau, at 3.5 s/arch. Two documents are too few (loses three bands). The
    dump-derived prediction (0.24/1.61/1.52/0.51/0.17) had the direction right; the
    measured metric is better still in the first three bands. The choice is LOSS-
    specific: the same four documents under JSD are WORSE than JSD's own 8 docs
    (band 2: 3.63 vs 2.65), so a document set is chosen for one (loss, protocol).
    CAVEAT: the four documents were picked with all 200 labels of this pool and are
    scored on the same pool; the half-pool held-out version (43) still beat 8 docs in
    4/5 bands, which is the honest lower bound. Not search-legal until --doc_ids is
    added to search.py (task_knobs refuses it on purpose).
    RECOMMENDATION (Llama): gov_margin_pp128_s32_chat_d4L as the search objective
    once search.py can express doc_ids; halves the 29 h W-axis and 7.3 h MCKP costs.

45. RESTRICTING TO COPIED / LONG-RANGE TOKENS DOES NOT TRAVEL. (2026-09-18)

    Copy structure of each scored window (save/token_ref/, written by
    utils.data.write_token_ref) joined onto the token dumps by (doc, pos). In
    gov_report 87-90% of scored tokens already occurred earlier in the document
    (wikitext2 61-63%); 59% of those point back into the prompt, not the window.
    Mean of band+front vs that cell's JSD (6 cells = 2 models x {s32, s128, wt2}):
                                      L s32  L s128  Q s128  Q s32  L wt2  Q wt2
      margin loss, all tokens         -0.50  -0.17   -0.32   -0.54  -1.18  -0.84
      margin loss, copied tokens      -0.38  -0.17   -0.44   -0.46  -0.95  -1.06
      CE, copies from >512 back       -0.85  -0.73   (>0)    -0.11   -0.56   (>0)
      margin loss, copies >2048 back    .    -0.26   +0.43     .       .      .
    Restricting margin loss to copied tokens beats the unrestricted version in 2/6
    cells and loses in 4/6 — with 90% of tokens being copies it barely changes the
    token set. The long-range restriction is model-specific: CE on copies from >512
    back is Llama's best offline variant (-0.85, -0.73) and weak-to-harmful on Qwen,
    and margin loss on >2048 copies hurts Qwen (+0.43). So the retrieval argument
    ("KV quantisation breaks long-range copying, weight those tokens") is not
    supported on natural text; plain margin loss already captures what travels.
    Measuring retrieval directly would need planted long-range repeats, which edges
    toward RULER's own generator (contamination) — not pursued.

44. TEACHER-MARGIN LOSS, MEASURED ON BOTH FULL POOLS: IT REPLACES JSD. (2026-09-18)

    loss_func='margin' (38c) measured on all 200 archs of both pools. Margin minus its
    JSD twin (same group, same protocol, same cost), band / front:
                                   Llama            Qwen
      gov pp128_s32 chat          -0.29 / -0.11    -0.96 / -0.48   (Qwen band CI excludes 0)
      gov pp128_s128 chat         -0.18 / +0.30    -0.07 / -0.24
      gov pp512_s128 chat         -0.01 / -0.51    -0.76 / -0.98
      wt2 pp512_s128 chat         -0.25 / +0.07    -0.50 / -0.05
      gov pp128_s128 chat n32     -0.40 / -0.26    -0.34 / -0.35
    Band better in 10/10 cells, front in 7/10; in-box tau higher in every cell. Single
    paired bootstraps mostly include 0 — the evidence is the consistency, not any one
    interval. Best per cost tier (mean of band+front, in-box tau, s/arch):
      Llama  gov_margin_pp128_s32_chat      0.99  tau 0.691   6.7 s  (JSD twin 1.19)
             gov_margin_pp128_s32_chat_n32  0.95  tau 0.713  26.8 s
             gov_ce_pp128_s128_chat_n128    0.94  tau 0.664  91.1 s
      Qwen   gov_margin_pp512_s128_chat     0.58  tau 0.765   6.7 s  (JSD twin 1.46;
             previous best gov_jsd_pp512_s128_chat_sl16384 0.99 at 13.7 s)
             gov_margin_pp128_s128_chat_n32 0.60  tau 0.781  22.8 s
             wt2_margin_pp512_s128_chat     1.15  tau 0.738   1.4 s  (wt2 JSD 1.42)
    Qwen's 0.58 is within ~0.15 of its label-noise floor (0.40 / 0.45). The offline
    prediction (38c: margin beats JSD in every model x protocol cell) held on the
    measured metric. It also slots straight into 42's hybrid: wt2_margin is the better
    cheap search objective on both models, gov_margin the better re-rank.

43. MORE DOCUMENTS IS NOT WHY n HELPS — IT IS *WHICH* DOCUMENTS. (2026-09-17)

    Per-document JSD from the token dumps (32 docs x ~195 archs per model) lets the
    document axis be taken apart without any GPU work.

    (a) NOISE AVERAGING IS REAL BUT SMALL. In-box reliability of the doc mean
    (Spearman-Brown from a 16-vs-16 doc split): Llama n4 0.81, n8 0.90, n32 0.97;
    Qwen 0.87 / 0.93 / 0.98.

    (b) AND IT DOES NOT BUY REGRET. Band regret of RANDOM k-document subsets
    (held-out arch halves, 20 repeats):
        k            1     2     4     8    16    all 32
        Llama     2.42  1.76  1.42  1.41  1.46    1.54
        Qwen      1.14  0.86  1.00  0.85  0.74    0.93
    Past k~4-8 the curve is flat and non-monotone: averaging more documents pulls the
    metric toward the CORPUS mean, which is not the RULER-aligned direction. So the
    n-ladders in 32/38 (Qwen 1.21 -> 1.01 from n8 to n32) were not "more samples";
    the n32 set simply contains better-aligned documents than the first 8.

    (c) A FEW CHOSEN DOCUMENTS BEAT ALL 32. Greedy forward selection maximising in-box
    tau on one half of the archs, scored on the other half:
        k            1     2     4     8   | all 32
        Llama     1.53  1.17  1.34  1.27   | 1.54
        Qwen      0.90  0.52  0.74  0.66   | 0.93
    Two documents, 1/16 of the cost, lower regret than the full set on both models.

    (d) BUT THE CHOICE DOES NOT TRANSFER. Per-document in-box tau correlates across
    protocols within a model (Llama s32 vs s128 +0.32, Qwen +0.56) and NOT AT ALL
    across models (Llama vs Qwen -0.03). Using one setting's chosen documents on
    another (band regret, all archs; compare with that target's own-best and all-32):
        chosen on Llama_s32 -> Llama_s128  1.77/1.70/2.01 (own 1.35, all 1.53) WORSE
        chosen on Llama_s32 -> Qwen_s128   0.90/1.22/1.30 (own 0.58, all 0.93) no gain
        chosen on Qwen_s32  -> Qwen_s128   0.47/0.51/0.97 (own 0.58, all 0.93) BETTER
    So document selection needs RULER labels from the SAME model and (on Llama) the
    same answer protocol — i.e. it is a way to make an EXISTING labelled pool cheaper
    to reuse, not a way to skip building one. Where a pool exists it is the cheapest
    win on the table: gov JSD on 2 chosen docs is ~1.5 s/arch, wikitext2 money for
    gov_report quality.

42. COST-AWARE METRIC CHOICE: THE PURE METRIC IS NEVER THE RIGHT BUY. (2026-09-17)

    Priced at 11,000 arch evaluations and 10 budgets, with MEASURED s/arch:
      Llama  wt2_jsd/ce_pp512_s128_chat 1.4 s = 4.3 GPU-h   band 1.71 / 1.95
             gov_jsd_pp128_s32_chat     7.4 s = 22.6        1.20
             gov_jsd_pp512_s128_chat_sl16384 13.7 = 41.9    1.24
             gov_ce_pp128_s128_chat_n32 22.8 s = 69.6       1.06
             gov_ce_pp128_s128_chat_n128 91 s  = 278.4      1.01
      Qwen   gov_jsd_pp128_s128_chat     6.0 s = 18.2       1.21
             gov_jsd_pp512_s256_chat     6.3 s = 19.2       0.81
             gov_jsd_pp512_s128_chat_sl16384 13.7 = 41.9    0.89
             gov_jsd_pp128_s128_chat_n32 22.8 s = 69.6      1.01
    HYBRID (search on the cheap metric, then MEASURE the expensive one on the top-K per
    budget — K x 10 extra evaluations, nothing else):
      Llama  wt2_ce  + top3 gov_ce_..._n128   band 0.96 at  5.0 GPU-h  (pure 1.01 at 278)
             wt2_jsd + top3 gov_ce_..._n32    band 1.02 at  4.5        (pure 1.06 at  70)
             wt2_ce  + top3 gov_jsd_..._sl16384 0.97 at  4.4           (pure 1.24 at  42)
      Qwen   wt2_jsd + top5 gov_jsd_pp512_s256_chat 0.81 at 4.4        (pure 0.81 at  19)
             wt2_jsd + top3 gov_jsd_..._n32   band 0.87 at  4.5        (pure 1.01 at  70)
             wt2_jsd + top5 gov_jsd_..._sl16384 0.89 at 4.5            (pure 0.89 at  42)
    The re-rank is 30-50 measurements total, so search cost stays ~4.5 GPU-h whatever
    the re-rank metric costs: 8-60x cheaper than running the good metric as the search
    objective, at equal or better regret. K=3-5 is enough; K=1 is not (Llama 1.97).
    PER BAND the hybrid matches the pure re-rank EVERYWHERE (Llama 1.58/1.35/1.44/0.71/
    0.03 vs identical; Qwen 1.90/1.80/0.24/0.85/0.17), and the cheap metric's own
    failure is concentrated in one band (Llama 4.35-4.49 GB: 4.84 alone -> 1.44 with a
    top-5 re-rank). So the cheap metric only has to put the good arch in the top 5.
    CAVEAT: this reuses the fixed 200-arch pool, so it prices the SELECTION but not the
    EXPLORATION — a search driven by wikitext2 visits different archs than one driven
    by gov_report, which the pool cannot show. That needs a real paired search run.

41. HOW THE METRIC IS USED IN THE SEARCH IS WORTH AS MUCH AS WHICH METRIC. (2026-09-17)

    A search scores most archs with the SURROGATE and measures only some, so the
    pool's "measure everything" regret is not what a search delivers. Simulated with
    the search's own ingredients — GP (Matern 3/2) on the per-layer encoding, trained
    on 100 archs, judged on the other 100, 6-8 repeats, band regret:
                                        Llama            Qwen
      measure every arch                 1.19             0.83
      surrogate prediction only          1.29 (+0.10)     1.05 (+0.22)
      measure the 2 best predicted/box   1.14             0.94
      measure the 3 best predicted/box   1.13             0.88
      measure the 5 best predicted/box   1.19             0.83
    Surrogate rank quality tau 0.97 / 0.95. So the surrogate costs 0.1-0.2 and
    MEASURING THE TOP 3-5 PREDICTED PER BUDGET BUYS ALL OF IT BACK, for 3-5 forwards.

    (b) SURROGATE PREDICTABILITY IS ITSELF A METRIC-SELECTION CRITERION. Same
    protocol, per candidate (surrogate tau | exact | surrogate-only | +top3):
      Llama gov_ce_pp128_s128_chat_n128   0.959 | 0.87 | 1.11 | 0.84
            gov_ce_pp128_s128_chat_n32    0.954 | 0.90 | 1.11 | 0.87
            gov_jsd_pp512_s128_chat_sl16384 0.951 | 0.92 | 0.95 | 0.91
            gov_jsd_pp128_s32_chat        0.967 | 1.14 | 1.22 | 1.07
      Qwen  gov_jsd_pp512_s128_chat_sl16384 0.949 | 0.48 | 0.63 | 0.48
            gov_jsd_pp128_s128_chat_n32   0.947 | 0.47 | 0.89 | 0.52
            gov_ce_pp128_s128_chat_n128   0.866 | 1.02 | 2.59 | 1.48
            wt2_jsd_pp512_s128_chat       0.942 | 0.90 | 1.45 | 0.92
    Qwen's CE is the case to remember: its measured regret (1.02) looks ordinary, but
    the GP predicts it far worse than any JSD (tau 0.866) and surrogate-only selection
    on it costs 2.59. A metric the surrogate cannot model is a bad SEARCH objective
    even when it is a fine offline ranker. (Exact columns differ from the full-pool
    numbers because they are computed on 100-arch halves — compare within the table.)

    (c) BUDGET-EDGE RULE: none. Restricting the pick to archs within 2 / 5 / 10% below
    the budget leaves front regret unchanged (Llama 1.18, Qwen 1.03) — the argmin
    already sits near the budget. And the KV tie-break of 40 is BAND-only on Llama: on
    the FRONT it hurts there (1.18 -> 1.57 / 1.64 / 2.19 at 1 / 3 / 5%) while it keeps
    helping Qwen (1.03 -> 1.03 / 0.84 / 0.75). Apply it on Qwen, not on Llama.

40. TIE-BREAKING INSIDE THE METRIC'S NOISE IS FREE REGRET. (2026-09-17)

    Once 39 is priced in, the in-band argmin is fragile: several archs sit within the
    metric's own run-to-run drift of the minimum, and which one wins is luck. Rule:
    among archs whose metric is within delta of the box minimum, take the one with the
    highest eff_kvbits (or the most memory). Uses NO labels, so it is deployable.
    Held-out (half pool, 40 memory-stratified splits, metric perturbed by its measured
    0.7% drift), band regret of the recommended metric:
        rule                 Llama              Qwen
        plain argmin         1.41 +- 0.06       1.10 +- 0.05
        prefer KV,  1%       1.35 (-0.06)       1.01 (-0.09)
        prefer KV,  3%       1.23 (-0.17)       0.81 (-0.29)
        prefer memory, 1%    1.35 (-0.06)       1.21 (+0.11)
        prefer memory, 3%    1.28 (-0.13)       1.28 (+0.19)
        prefer low W, 1%     1.36 (-0.05)       1.06 (-0.04)
    Chosen on the training half: Qwen picks "prefer KV 3%" 26/40; Llama splits between
    "prefer memory 3%" and "prefer KV 3%" 13/13. Qwen's gain is the in-box KV/W tilt
    of finding 19 turned into a decision rule; Llama's is weaker and its direction is
    not settled.
    WITHOUT drift — which is what a SEARCH sees (39) — held out over 60 splits:
        rule        Llama                 Qwen
        plain       1.36 +- 0.06          1.10 +- 0.05
        KV 1%       1.38 (+0.02)          1.05 (-0.05)
        KV 3%       1.26 (-0.10 +- 0.08)  0.87 (-0.23 +- 0.03)
        KV 5%       1.35 (-0.01)          0.68 (-0.42 +- 0.04)
        memory 3%   1.26 (-0.10 +- 0.05)  1.32 (+0.22)
    Chosen on the training half: Qwen KV 5% 47/60; Llama 'plain' 25/60. So the KV
    tie-break is a REAL, label-free gain on Qwen (-0.42 at 5%) that does not depend on
    the drift of 39, and is marginal on Llama (-0.10, direction unsettled). Qwen's
    memory tie-break is actively harmful.
    (2026-09-17, later) THE GAIN IS A SUBSTITUTE FOR METRIC QUALITY, NOT AN ADD-ON.
    Repeating it on each model's BEST metric (gov_jsd_pp512_s128_chat_sl16384) inside
    the surrogate simulation of 41, band regret:
                                   Llama            Qwen
      measure all                   0.92             0.48
      measure all + KV tie 3%       1.26 (worse)     0.47 (nil)
      surrogate only                0.95             0.63
      surrogate only + KV tie 3%    1.25 (worse)     0.88 (worse)
      top3 measured                 0.91             0.48
      top3 measured + KV tie 3%     1.22 (worse)     0.53 (worse)
    The -0.42 of the table above was measured on Qwen's WEAKER gov_jsd_pp128_s128_chat
    (1.10 -> 0.68). With a metric that already resolves the band there is nothing left
    for the prior to fix and it starts overriding good information. Two rules follow:
    never tie-break on SURROGATE values (their near-ties are prediction error, not real
    ties: 0.63 -> 0.88), and re-measure the gain against the metric actually in use.
    PROPOSED (not implemented): an opt-in tie-break in post_search.select_joint
    (--tie_break eff_kvbits --tie_tol 0.03), off by default, for weak-metric runs only.
    (First run of this test showed "no effect" because a RELATIVE tie was applied to
    LOG metric values; in log space the tolerance is additive, log1p(tie).)

39. [WITHDRAWN 2026-09-18] "DIVERGENCE METRICS DRIFT RUN TO RUN". THEY DO NOT.

    CONTROLLED REPEAT (jobs 952621-952632: 12 archs, 4 stored metrics re-measured
    under current code with --force): gov_ce_pp128_s128_chat, gov_jsd_pp128_s32_chat,
    gov_jsd_pp512_s128_chat and wt2_jsd_pp512_s128_chat all came back BIT-IDENTICAL,
    12/12 each, 0.000% difference. JSD is as reproducible as PPL.
    So the 0.6-1.4% spread I measured from archive/<ts>/ was NOT run-to-run noise:
    those folders are rotated when a value is overwritten because the CODE or the
    metric definition changed (e.g. '260731_105959_bench_code_update'), so I was
    comparing July code with September code and calling it noise. Everything that
    followed from it is void: the 'realistic regret' re-ranking that put CE on top
    for Llama because it 'has no teacher pass to drift' (the face-value ranking
    stands instead), and the framing of 40 as noise insurance. The dense_logits
    cache remains worth doing for job time (~1 min/job), not for reproducibility.
    LESSON: archive/<ts>/ is a version history, not a repeat experiment. A repeat
    costs 12 jobs; I should have run it before building three findings on the other
    reading. The original observation that prompted all this — measured margin vs
    the same formula computed offline from the token dumps differing by a CONSTANT
    +3.9% (rank tau 0.947, same in-box pick 6/6) — is still unexplained and is now
    the only live piece of this finding.

    [Original text follows, kept for the numbers it cites.]
39b. ORIGINAL (WRONG) FINDING: divergence metrics are not reproducible run to run.

    SCOPE FIRST (the correction): a SEARCH builds one evaluator and computes the
    FP-teacher logits ONCE, then scores every arch against that same tensor, so the
    per-arch drift below cannot exist inside a search run. It exists in
    correlation.py, which measures ONE ARCH PER JOB and therefore gives every arch
    its own teacher draw. So this is a caveat on how well the 200-arch pool
    ESTIMATES a metric's quality, not on how the metric behaves when deployed.
    Empirical check on the metrics that have repeated measurements (band/front over
    the same 200 archs, one draw vs the mean of two): gov_jsd_pp128_s32 2.12/2.46 vs
    2.23/2.75, gov_jsd_pp512_s128 1.18/1.26 vs 1.18/1.25, wt2_jsd_pp512_s128
    unchanged — i.e. averaging the noise away does NOT move regret, so the +0.35
    simulated below overstates the practical effect for those metrics. The
    tightly-clustered chat metrics are the untested case (jobs 952621-952632).
    PRIORITY: the dense_logits cache is a compute saving (~1 min/job) and a
    cleanliness fix for the harness, NOT a lever on search quality.

    Found while cross-checking the new margin metric against the value computed
    offline from the token dumps: same arch, same protocol, 1.61 vs 1.55 (+3%).
    Within ONE job the same protocol is BIT-IDENTICAL (gov_jsd_pp128_s128_chat_n32
    vs its token-stats twin: max |diff| 0 over 198 archs), so metric order inside a
    job is irrelevant. Across jobs it is not. Archived re-measurements of the same
    (arch, metric) in this pool:
        PPL / CE family (student only)        0.0e+00   exactly reproducible
        gov_jsd_pp512_s128                    0.58% median, 3.7% max
        gov_jsd_pp128_s32                     0.69% median, 4.7% max
        gov_jsd (full sequence)               1.0%   median
        gov_jsd_kt (key-token)                4.6%   median
    The student is reproducible (PPL proves it), so the drift is in the FP-TEACHER
    logits — the one part of a JSD measurement that is recomputed per job.

    WHY IT MATTERS: regret with the metric perturbed by that much noise
    (multiplicative, per arch, mean of band+front):
        metric                          exact   +0.6%   +1.4%    +3%
        Llama gov_jsd_pp128_s32_chat     1.19    1.54    1.71    2.12
        Llama gov_jsd_pp512_s128_chat    1.62    1.60    1.62    1.87
        Llama wt2_jsd_pp512_s128_chat    1.67    1.78    2.03    2.23
        Qwen  gov_jsd_pp128_s128_chat    1.12    1.14    1.24    1.34
        Qwen  gov_jsd_pp512_s128_chat    1.45    1.41    1.38    1.37
    Llama's RECOMMENDED metric is the fragile one: at its own measured
    reproducibility (0.6-1.4%) its regret is 1.5-1.7, i.e. no better than the
    pp512_s128 metrics it was picked over. Every ranking in findings 26-38 was read
    off ONE measurement per metric and is therefore optimistic for tightly-clustered
    metrics. Score candidates under their measured run-to-run noise before picking.

    THE DRIFT IS PER-ARCH, NOT A COMMON SCALE SHIFT (so the simulation above is the
    right model): splitting each archived re-measurement into a median ratio and the
    spread around it — gov_jsd_pp512_s128 common 0.19% / per-arch 0.92%,
    gov_jsd_pp128_s32 0.14% / 1.41%, gov_jsd_pp512_s32 0.62% / 1.25%, and for the
    metrics with no answer window it is far worse: gov_jsd 0.26% / 8.1%,
    gov_jsd_lt128 0.65% / 8.4%, gov_jsd_kt 0.45% / 12.4%.

    RE-RANKED with family-specific drift (CE/PPL exact, answer-window JSD 0.7%,
    key-token 4.6%), mean of band+front, p90 over 200 draws:
      Llama  gov_ce_pp128_s128_chat_n128   0.94 exact = 0.94 realistic (p90 0.94)  91 s
             gov_ce_pp128_s128_chat_n32    1.02          1.02          (1.02)      23 s
             gov_jsd_pp512_s128_chat_sl16384 1.29        1.34          (1.56)      14 s
             gov_jsd_pp128_s32_chat (current) 1.19       1.54          (1.93)       7 s
      Qwen   gov_jsd_pp512_s128_chat_sl16384 0.99        0.96          (1.18)      14 s
             gov_jsd_pp128_s128_chat_n32   0.95          1.09          (1.24)      23 s
             gov_jsd_pp128_s128_chat (current) 1.12      1.14          (1.23)       6 s
             gov_ce_pp128_s128_chat_n128   1.23          1.23          (1.23)      91 s
    Reproducibility REVERSES the CE-vs-JSD verdict on Llama: CE's advantage is not
    only its measured regret but that it has no teacher pass to drift. On Qwen the
    order is unchanged (CE is worse either way) and the current pick is fine.

    FIX AT THE SOURCE (not yet done): dense_logits are arch-INDEPENDENT, so cache
    them per (model, group, spec hash) on disk instead of recomputing them in every
    job. That removes the drift entirely, makes JSD as reproducible as PPL, and
    saves the teacher pass (~1 min/job). Size per model is ~3 GB for the chat groups
    (B_lt128_chat 0.26 GB, B_lt128_chat_n32 1.0 GB, B_pp_chat 1.0 GB, A_pp_chat
    0.5 GB). Second-best: make the teacher pass deterministic.

38. WHERE THE REGRET LIVES (BANDS), AND THE ONE VARIANT THAT TRAVELS. (2026-09-16)

    (a) REGRET IS CONCENTRATED IN THE TRANSITION BANDS. Splitting the sliding memory
    windows into 5 memory ranges (per-band regret of the recommended metric):
      Llama  3.98-4.22 GB RULER  3.8% spread  5.6 -> 0.50 | 4.19-4.36 19.4% 27.8 -> 2.32
             4.35-4.49 39.1% 31.6 -> 2.23 | 4.47-4.92 63.2% 32.2 -> 0.68 | 4.87-5.83 81.5% -> 0.39
      Qwen   3.91-4.07 45.2% 18.3 -> 1.25 | 4.06-4.35 57.6% 37.1 -> 2.41 | 4.31-4.53 70.3% -> 0.22
             4.51-4.87 78.9% -> 0.51 | 4.84-5.36 81.7% -> 0.19
    The two bands where RULER climbs steepest carry nearly all of it; the top band is
    solved (<=0.4) and the bottom Llama band has only 5.6 pts to lose. In-box tau is
    0.6-0.87 in EVERY band, including the worst — ordering is not what separates
    metrics, the few near-ties at the top of each band are. Front regret is likewise
    lumpy: most budgets cost 0 and two or three carry the average (wt2_jsd_pp512_
    s128_chat loses 12.6 pts at ONE Llama budget - a single bad pick, not a uniformly
    worse metric).

    (b) CE vs JSD, FULL FACTORIAL, IDENTICAL DOCUMENTS (band/front):
      Llama  pp128_s128 chat   n8 JSD 1.59/1.66  CE 1.59/1.63
                               n32   1.63/1.66     1.06/0.98
                               n128  1.60/1.71     1.01/0.87
             pp128_s32  chat   n8   1.20/1.18     1.42/1.82
             wt2 pp512_s128    n128 1.71/1.63     1.95/2.06
      Qwen   pp128_s128 chat   n8   1.21/1.03     1.35/1.63
                               n32   1.01/0.88     1.70/1.58
                               n128  1.03/0.88     1.35/1.10
             pp128_s32  chat   n8   2.18/1.38     2.87/2.69
             wt2 pp512_s128    n128 1.57/1.27     1.86/1.16
    CE helps ONLY Llama and only at stride 128 with n>=32; on Qwen it is worse
    everywhere while JSD gains from n (1.21/1.03 -> 1.01/0.88 at n32, flat after).
    No CE-vs-JSD pair's paired bootstrap excludes 0 on the 200-arch pool. Robust
    aggregation does not explain CE's n-dependence (trimming at n=8 gives 1.54/2.06
    vs CE-mean 1.21/0.86 at n=32).

    (c) TEACHER-MARGIN EROSION IS THE ONLY VARIANT THAT TRAVELS. ~36 offline variants
    from the token dumps, mean of band+front, vs that cell's JSD:
                                   Llama s32  Llama s128  Qwen s128  Qwen s32
      margin loss relu(m_p - m_q)     -0.50      -0.17      -0.32     -0.54   <- all 4
      CE (same tokens)                -0.56      -0.42      +0.74     +0.30
      CE log-mean                     +0.01      +0.02      -0.33     -0.67
      |margin distortion|             +1.52      -0.59      -0.01     -0.11
      flip rate                       +0.06      -0.47      +0.04     +0.05
      top-5 TV                        -0.41      +0.15      +0.13     -0.21
    m_p / m_q = the log-prob gap between the TEACHER's top-2 tokens, read on the
    teacher and on the candidate. Held-out guard (best variant chosen on half the
    archs, scored on the other half, minus JSD): -0.41+-0.08, -0.54+-0.11,
    -0.08+-0.04, -0.54+-0.08. Documents are NOT the lever: 32-doc split-half
    reliability 0.97-0.99, per-doc in-box tau 0.68-0.81 with little spread.
    IMPLEMENTED as loss_func='margin' (utils/loss.MarginLoss, eval_loss, registry
    gov_margin_* / wt2_margin_*) — search-legal, same cost as JSD, and the _n32
    names re-measure the dumps' exact protocol so the measured value cross-checks
    the offline number. Measuring on both pools: jobs 944421-944820. [pending]
    CAVEAT: the four cells share one 200-arch pool and one label set, so "beats JSD
    in 4/4" is 4 correlated tests, not 4 independent ones.

37. WHAT IS LEFT IN THE "REST", AND A PER-TOKEN CAPTURE TO ATTACK IT. (2026-09-15)

    (a) LLAMA 16K FLOOR, CORRECTED. Llama@32K exact SE / binomial bound = 0.87
    (median 1.14 vs 1.35). Scaling the 16K bound: SE 1.36 -> 1.18 pts, floor band/front
    0.40/0.55 -> 0.31/0.44 (mean 0.48 -> 0.37). Llama's recommended metric (1.19) is
    therefore ~0.8 above its floor, not ~0.7.

    (b) NOT LAYER-LOCALISED. Per-layer settings (K/V bits, K/V kept dim, W attn/mlp
    bits; 190 Llama / 168 Qwen features) against the in-box residual RULER rank -
    metric rank (20 non-overlapping boxes, within-box permutation, BH): many cells
    reach q<0.05, but the effect is the SAME in every layer: Llama KV bits and V
    kept dim +0.16 to +0.20 (early and late alike), W -0.07 to -0.13; Qwen W -0.14,
    KV +0.05 to +0.08. The residual is the W/KV price again, at rank level
    (regret-level held-out gain was only -0.11 / -0.01, finding 35). Layer-targeted
    protocols (sink size, early-layer weighting) have nothing to fix.

    (c) THE QWEN "BITS vs PRUNING" BIAS IS WEAKLY IDENTIFIED. Mean KV bits and mean
    kept dim correlate +0.97 (Llama) / +0.99 (Qwen) inside memory boxes of this pool,
    so their contrast is a thin residual. On Qwen the metrics' in-box association
    with it falls monotonically with stride (gov pp512: s32 +0.20, s64 +0.16, s128
    +0.07, s256 0.00, s512 -0.02; RULER +0.05), but on Llama it rises (wt2 pp512:
    s32 +0.16 -> s128 +0.58; RULER +0.32). No shared mechanism; do not act on the
    -0.25 beyond keeping stride >= 128. Separating bits from pruning needs a pool
    that varies them independently.

    (d) PER-TOKEN CAPTURE (code). utils/eval.token_stats_seq + eval_loss(token_stats=)
    record, for every scored token: JSD (exact per-row term of JSD()), KL(teacher ||
    student), CE of student and teacher on the reference token, teacher top-1 prob /
    top1-top2 log margin / entropy, the student's margin on the TEACHER's top-2,
    argmax flip, and top-5 TV. Registry kind='token_stats' tasks (value = their JSD
    twin, checked against the token mean; excluded from search and post_search)
    write <measure dir>/token_stats/<name>/<idx>.npz:
      gov_tok_pp128_s128_chat_n32, gov_tok_pp128_s32_chat_n32 (recommended
      protocols at 32 docs), gov_tok_pp512_s128_chat, wt2_tok_pp512_s128_chat.
    One GPU pass then scores offline: fork-weighted JSD (teacher margin quantiles),
    flip / soft-flip / margin-loss on forks, KL, CE on identical tokens, top-5 TV,
    robust aggregations (median, log-mean, trimmed), chunk position and stride
    phase, per-document reliability and per-document tau. Queued with the loss x n
    factorial on both pools (jobs 935446-935845). [results pending]

36. SHOULD THE RULER SCORER BE CHANGED? NO. (2026-09-15)

    The scorer is the official one: case-insensitive substring match (ALL refs for
    niah/vt/cwe/fwe, ANY alias for QA) with the official generation caps (niah 128,
    cwe 120, fwe 50, qa 32, vt 30). Audited on every per-example dump (Qwen@16K,
    Llama@32K; 200 archs x 650 samples each):
      - digit-grouping false negatives ("2,568,270" vs 2568270): 0.04% / 0.00%
      - full credit while listing extra candidates: 1.8% / 0.1% (Qwen multikey_3
        12.5%), and it rises with arch quality (rho +0.51), so it is not a
        low-bit exploit
      - outputs that hit the cap: 35% / 33%, but the rate tracks arch RULER at
        rho -0.89 / -0.98. Of the capped AND wrong ones, most are the model
        answering then continuing (niah/vt), looping (Llama 35-67% by task), or
        paraphrasing context instead of answering (QA). Those are real failures,
        not cut-off answers, and a larger cap would only feed substring luck.
    Re-scoring both pools, (a) lite = number normalisation + precision penalty for
    extra listed candidates, (b) full = (a) + SQuAD-F1 for QA:
                             in-box tau vs official  reliability  floor  rec. metric regret  metric order rho
      Qwen@16K  official           1.00                0.988      0.40        1.12               1.00
                lite               0.95                0.987      0.41        1.23               0.99
                full (+QA F1)      0.90                0.988      0.39        1.03               0.91
      Llama@32K official           1.00                0.988      0.25        1.45               1.00
                lite               0.97                0.987      0.26        1.51               1.00
                full (+QA F1)      0.94                0.989      0.27        1.46               0.98
    No variant lowers label noise or the floor, and none changes which metric wins.
    The only regret drop (Qwen, QA F1) comes from penalising Qwen's full-sentence
    answers (22% of its credited QA samples have F1 < 0.5): that measures verbosity,
    i.e. a different target, not a cleaner label. The noise is SAMPLING (50 per task
    -> SE 1.1-1.2 pts); only more samples or seeds reduce it. Side note: Llama's
    16K floor (0.48) uses the binomial UPPER BOUND; with exact SE at 32K it is 0.25.

35. REGRET LEDGER: WHICH PART OF THE REGRET IS WORTH ATTACKING. (2026-09-15)

    Method: give each candidate cause an "if this were perfect" test, so the causes
    are ranked by how much regret they can remove, before spending GPU on any.
      label noise   -> label_noise_floor (perfect metric + per-arch RULER SE)
      metric noise  -> gov JSD doc sets are NESTED (n4 < n8 < n128, same data_seed),
                       so docs 5-8 = 2*M8 - M4 and docs 9-128 = (128*M128 - 8*M8)/120
                       are independent replicates: in-box split-half reliability,
                       and regret extrapolated to n = inf in 1/n
      a structural  -> add beta*direction to z(log metric), beta chosen on half the
      misweighting     pool, scored on the other half (40 memory-stratified splits);
                       a gain that survives held-out = a real bias of the metric
      rest          -> whatever none of the above removes
    Reliabilities (in-box): RULER label 0.98 Llama / 0.99 Qwen (label sd 9.8 / 10.8
    pts vs SE 1.3 / 1.2). gov JSD pp128_s32: Llama 0.95 at n4, 0.97 at n8; Qwen 0.84
    at n4, 0.91 at n8. Regret vs n (band/front): Llama n4 2.11/2.61, n8 2.23/2.76,
    n128 2.15/2.59 (flat); Qwen 2.33/2.39, 2.22/1.74, 1.90/1.86 (band only).

    Ledger, mean of band and front (held-out gains are on half pools):
                                   observed  floor  doc noise  W/KV  structural        rest
      Llama gov_jsd_pp128_s32 raw    2.50    0.48     0.08     1.02   -                 ~0.9
      Llama gov_jsd_pp128_s32_chat   1.19    0.48    ~0.08*    0.11  #2-bit K layers 0.11 ~0.4
      Qwen  gov_jsd_pp128_s32 raw    1.98    0.40     0.16     0.92   -                 ~0.5
      Qwen  gov_jsd_pp128_s128_chat  1.12    0.40    ~0.16*    0.01  bits-vs-prune 0.25 ~0.3
      (* from the raw twin; the chat n32/n128 factorial measures it directly)
    Directions tested: KV vs W, K vs V, KV bits vs ThinK pruning, KV early vs late
    layers, W early vs late, W attn vs MLP, worst KV layer, # 2-bit K layers,
    # 2-bit W linears. Most make held-out regret WORSE (they fit noise). Survivors
    at 2 SE: Qwen "KV bits vs pruning" on BOTH gov (-0.25) and wt2 (-0.23), beta<0
    = the JSD metrics penalise ThinK channel pruning more, relative to bit-width,
    than RULER does, a bias shared across corpora; Qwen wt2 also under-penalises
    2-bit K layers (-0.19); Llama gov chat KV-vs-W and # 2-bit K layers (-0.11 each).

    Reading: the W/KV trade-off WAS the dominant error (~1.0 of the raw metrics'
    regret) and the chat/stride choice already removed it. What is left: floor
    (irreducible by any metric), doc noise (small; worth n>8 on Qwen only), one
    real structural bias on Qwen (pruning), and ~0.3-0.4 no structural summary
    explains, which only a different kind of measurement could reach.

    Data: RULER@32K per-example dumps (topk=5 per generated token) for all 200
    pool archs, 650 samples each (no 16K dumps exist for Llama; 32K labels, same
    prompt set sha for every arch; 32K memory refit from the arch formula,
    R^2=1.0). No FP teacher top-5 was dumped, so everything is quant-vs-quant.

    (a) BENCHMARK-INTERNAL CONFIDENCE DOES NOT RANK ARCHS. Per-arch means of the
    arch's own generation, scored like any proxy (band / front regret, in-box
    tau vs RULER@32K): per-sample MIN top1-top2 margin 4.98 / 5.87 / 0.376 (best
    of them), mean margin 7.88 / 18.80 / 0.291, mean chosen log-prob (CE-like)
    10.93 / 22.23 / 0.146, -top5 entropy 11.04 / 30.81, first-token margin
    10.71 / 18.35. On the SAME labels gov_jsd_pp128_s32_chat scores 1.67 / 1.22 /
    0.658 and wt2_jsd_pp512_s128_chat 2.01 / 1.61. Teacher-relative calibration
    beats self-confidence by 3-4x in regret. (An earlier remark that margins are
    quantised in 0.25 steps was wrong: resolution is 1e-4, 0.9% exact ties.)

    (b) FAILURES ARE RANK-2 SWAPS AT FRAGILE FORKS. 68,992 (sample, memory-
    neighbour pair) cases where one arch is right and the other wrong: they
    diverge early (median token 2; 26% at token 0; single_1/2, qa_hotpot at 0).
    At the divergence the winning token is in the loser's top-5 74.8% of the time,
    65% of those at rank 2 (~48% of all cases), median log-prob gap 0.75 nats. The
    fork is uncertain for BOTH archs: loser margin 0.62, winner margin 1.00
    (median), against 4.31 over all generated tokens — only 9-14% of tokens are
    that close. So a sample's score is decided at a few near-tied tokens, which
    is why memory neighbours spread 24 pts and why per-arch RULER SE is ~1.4.

    (c) THE CONFIDENCE LOSS IS ARCH-WIDE, NOT A SAMPLE-LEVEL WARNING. On the shared
    prefix before divergence the right arch has +0.448 nats more margin than the
    wrong one — but orienting the SAME pairs by arch-level RULER gives +0.541, and
    same-outcome pairs oriented by arch RULER give +0.262. The better arch is
    diffusely more confident everywhere; the prefix does not foretell which
    sample flips.

    Reading for CE vs JSD: what decides RULER is how quantisation re-orders the
    top-2/3 candidates where the FP distribution is itself near-tied. JSD to the
    teacher sees that reallocation directly; CE to the reference text only moves
    when the reference token is one of the tied candidates, and ~86% of tokens
    are confident (margin >1 nat) where CE barely changes. Prediction to check
    against the running loss x n factorial: CE <= JSD at equal n, and the gap
    does NOT close with n. A teacher-relative fork-weighted loss (JSD or top-1
    flip rate on positions where the FP margin is small) targets the mechanism
    and is the untested candidate this suggests; self-confidence features (a)
    are ruled out. Caveats: 32K not 16K; divergence locates, not proves, cause.

32. THREE CORRECTIONS, AND HOW TO USE gov_report WITHOUT PAYING FOR IT. (2026-09-15)

    (a) COST MODEL WAS INVERTED FOR wikitext2. Findings 18/20/31 priced metrics as
    n_sample x seqlen / 9550 s, calling gov_jsd (8 x 8192 = 66k tok) 4x CHEAPER than
    wt2_jsd (128 x 2048 = 262k tok). Measured, same hardware (correlation_eval logs):
        [34(a): wt2 is 4 windows, not 128 — the tok/s and PPL-path figures here are wrong]
        wt2_jsd_pp512_s128_chat   1.4 s/arch   ~190k tok/s   (2048 context)
        gov_jsd_pp512_s128        7.3 s/arch   ~9k tok/s     (8192)
        gov_jsd_pp512_s128_sl16384 13.6 s/arch ~10k tok/s    (16384)
        gov_ppl_pp512_s128        114 s/arch   (PPL path ~16x slower than the loss path)
    Independent check at search level, same method and budget (baseline NSGA-III,
    26,000 archs, st32_pp128): gov_report 23h44m vs wikitext2 7h43m = 3.1x. So
    gov_report is ~3-5x MORE expensive, not 4x less. The token model only holds WITHIN
    long contexts. utils/bench_calib._metric_cost now reads MEASURED medians
    (save/metric_recommend/metric_costs.json, --build_costs <log dir>) and, for an
    unmeasured name, scales a measured metric of the same corpus + seqlen + code path
    (loss vs PPL) by n and answer chunks, flagged as an estimate. The chat
    recommendations did not change (their tied sets were all gov_report).

    (b) FACTOR PARSER BUG in finding 31: corpus was read from the GROUP's first
    dataset, but group 'A' holds wikitext2 AND c4 and 'LB_ppl_*' narrativeqa AND
    qmsum, so every c4 / qmsum metric was mislabelled. Fixed (task's own dataset).
    Corrected: jsd->ppl drops from 7 to 4 pairs; seqlen 2048->8192 on Llama becomes
    12 clean pairs (-0.58* / -0.73*); c4 is WORSE than wikitext2 on Qwen (+0.45*) while
    qmsum/gov/nqa beat both. Re-run with --factors for the full corrected table.

    (c) "PPL BEATS JSD" IS CONFOUNDED, NOT (DIRECTLY) n_sample. All 7 original pairs
    were n=128 on both sides. 3 were the parser bug (wt2-JSD vs c4-PPL); of the 4 left,
    3 are wikitext2 where PPL reads the TEST split and JSD the TRAIN split (different
    documents), and the 1 clean gov_report pair (same docs, n=128) has PPL WORSE on band
    (+0.36 Llama, +0.30 Qwen, ns). But n itself matters on Qwen: within JSD
    gov_report pp128_s32, band 2.63 / 2.22 / 1.90 and local tau .455 / .543 / .611 at
    n = 4 / 8 / 128, while Llama is flat (2.18 / 2.23 / 2.15).
    CLEAN TEST LAUNCHED (400 jobs, both pools): cross_entropy LOSS vs JSD on IDENTICAL
    documents — CE tasks share their JSD twin's group — at n in {8, 32, 128} on Qwen's
    protocol (gov_*_pp128_s128_chat), a CE twin of Llama's protocol, and
    wt2_ce_pp512_s128 on the same train docs as wt2_jsd_pp512_s128 (separates the loss
    from the split). CE ranks like PPL and passes --loss_only, so if CE wins it is a
    usable search objective. [results pending]

    HOW TO USE gov_report CHEAPLY, measured regret + measured/estimated cost:
      1. HYBRID (biggest saving). Search on wikitext2 (1.4 s/arch), then measure gov_report
         ONLY on the top-K archs per budget by wikitext2 loss and pick the gov-best.
         Simulated on the 200-arch pools:
                           wt2 only   K=3        K=5        K=20       gov only
           Llama band/front 1.71/1.63 1.43/1.38  1.34/1.38* 1.20/1.20  1.20/1.20
           Qwen  band/front 1.57/1.27 1.22/1.03* 1.21/1.03  1.21/1.03  1.21/1.03
           (* = smallest K statistically tied with gov-only on both objectives)
         Cost for an 11,000-arch search: ~4.3 GPU-h of wikitext2 + 10 budgets x K x ~7 s
         of gov_report (~6-25 min), vs ~21 GPU-h for a gov_report search. CAVEATS: the
         re-rank can only pick among archs the wikitext2 search KEPT, and a real budget
         box holds many near-duplicates, so K may need to be larger than on this
         sampled pool. Needs a re-rank stage in post_search.select_joint and a real run.
      2. MODEL-SPECIFIC TRIMS of the gov_report metric itself (quality from existing
         pairs, raw pp128_s32; cost ~ proportional within gov_report, ESTIMATED):
           Llama: n=4 matches n=8 (band 2.18 vs 2.23, front 2.75 vs 2.76) -> ~2x cheaper;
                  seqlen 4096 does NOT (2.89/3.58 vs 2.23/2.76).
           Qwen:  n=4 does NOT (2.63/2.87 vs 2.22/1.74); seqlen 4096 roughly does
                  (2.31/1.89) -> ~2x cheaper, more if shorter contexts run faster per
                  token as they do at 2048.
      3. STRIDE = window. At window 128, stride 128 is one answer chunk: 6.0 s vs 7.4 s at
         stride 32 (~19%), and it is already Qwen's recommendation.

31. HOW TO CHOOSE A METRIC ACROSS stride / seqlen / corpus / window / chat / n /
    loss — THE REGISTRY AS A DESIGNED EXPERIMENT. (2026-09-15)
    Both pools now hold the IDENTICAL 80 non-key-token metrics, giving 146 metric
    pairs that differ in EXACTLY ONE knob. Effects are estimated only from those, so
    the unbalanced grid cannot confound them (the per-factor marginal means of finding
    20 could, and did). Reproduce: bench_selection_regret.py --factors --dir <pool>.
    Design holes: `prefill` has NO one-factor pairs (it always moves with the window);
    only 8 pure window pairs (window and stride were usually changed together); n and
    seqlen->16384 rest on 1-5 pairs. CIs are over budgets, NOT over metric pairs, so a
    1-2 pair contrast can carry a * and still not generalise — read the pair count.

    EFFECT OF EACH KNOB (negative regret = better; mechanism: global tau = order across
    capacity, local tau = order inside a budget, loading = W/KV trade-off)
      knob            pairs | Llama band  front  dGlob  dLoc  dLoad | Qwen band  front  dGlob  dLoc  dLoad
      stride 32->128      5 |  -1.04*  -1.84*  -0.06 +0.07 +0.50  |  -1.43*  -1.00*  +0.09 +0.23 +0.31
      stride 128->256     3 |  +1.06*  +0.51   -0.08 -0.07 +0.21  |  -0.67*  +0.24   -0.09 +0.03 +0.18
      stride 128->512     2 |  +1.72*  +0.92   -0.13 -0.10 +0.30  |  -0.73*  +0.33   -0.12 +0.03 +0.21
      corpus wt2->gov     9 |  -0.32   -0.98*  +0.03 +0.05 +0.09  |  -0.62*  -0.44   +0.01 +0.08 +0.10
      corpus gov->nqa    16 |  +0.30   +1.29*  -0.00 +0.00 -0.02  |  -0.01   -0.01   -0.00 -0.01 -0.02
      seqlen 2048->8192  20 |  -0.47*  -0.52   +0.01 +0.04 +0.04  |  -0.19   -0.17   +0.01 +0.03 +0.04
      seqlen 8192->16384  5 |  -0.12   -0.12   +0.00 +0.01 +0.01  |  -0.26   +0.08   +0.02 +0.04 +0.06
      kind  jsd->ppl      7 |  -1.25*  -0.87   +0.04 +0.09 -0.02  |  -0.55*  -0.45   +0.01 +0.05 +0.01
      chat  raw->chat    11 |  -0.24*  -0.39   -0.01 +0.02 +0.11  |  -0.08   +0.08   +0.01 +0.02 +0.05
      window 128->512     6 |  -0.21   +0.07   -0.00 +0.01 +0.06  |  -0.36*  +0.02   +0.02 +0.05 +0.06
      n (1-3 pairs each)    |  inconsistent in sign and size -> UNRESOLVED

    WHICH MECHANISM DRIVES REGRET (80 metrics, leave-one-metric-out R2):
                                   Llama band  front | Qwen band  front
      local tau only                  0.763   0.647  |   0.916   0.345
      |loading - target| only         0.567   0.529  |   0.887   0.335
      global tau only                 0.179   0.067  |  -0.030   0.230
      local + global                  0.766   0.639  |   0.914   0.507
      local + global + loading gap    0.748   0.631  |   0.914   0.503
    => LOCAL order is the dominant driver on both models. The W/KV loading is NOT extra
       information: it predicts regret well alone but adds nothing once local tau is in
       — it is one COMPONENT of local order (consistent with 27: a faster estimator of
       the same thing). Global tau matters ONLY for Qwen's front (0.345 -> 0.507), which
       is the finding-28 failure mode. Qwen's front stays half-unexplained (0.51).

    HOW EACH KNOB ACTS, read through the mechanism columns:
      * STRIDE is the W/KV dial and the largest lever. 32->128 raises loading +0.3-0.5
        and local tau, and helps BOTH objectives on BOTH models (the only robust,
        universal effect). Past 128 it keeps raising loading but ERODES GLOBAL tau
        (-0.08 to -0.13): Llama gets worse on band; Qwen's band improves while its
        front does not — i.e. over-striding trades global order for local order.
      * CORPUS (wt2->gov) and SEQLEN (2048->8192) improve LOCAL order and add a little
        loading; they never touch global tau. 16384 adds nothing over 8192. narrativeqa
        vs gov is model-dependent (Llama front +1.29 worse, Qwen flat).
      * CHAT adds a small amount of loading (+0.05-0.11); worth -0.24 band on Llama
        only. Directional interaction (2 blocks, ns): chat helps at stride 32 and hurts
        at stride 128 on Llama — it supplies loading stride would otherwise supply.
      * WINDOW barely moves any mechanism; choose it for cost, not quality.
      * PPL beats JSD on band on BOTH models (-1.25* / -0.55*) via local tau — but PPL
        is refused by --loss_only, so it cannot be a 2nd-stage search objective today.
    Interactions are directional only: every difference-in-differences here rests on
    1-4 matched 2x2 blocks and none excludes 0.

    DECISION ORDER THAT FOLLOWS (by leverage):
      1. stride: >= 128; above that, check FRONT (global tau), not band, before going
         higher — per model (Llama stops at 128, Qwen's band keeps improving).
      2. corpus: a long coherent document (gov_report) over wikitext2.
      3. seqlen: >= 4096-8192; do not pay for 16384.
      4. chat: small, model-dependent; mostly redundant once stride >= 128.
      5. window and n_sample: cheapest available — no measured quality effect.
      6. loss: PPL would help band on both models; supporting it in the 2nd stage is an
         engineering change worth considering (currently refused).
    WHAT WOULD CLOSE THE HOLES: one-factor pairs for prefill (window held fixed), n in
    {8, 32, 128} at a fixed protocol, window in {128, 512, 1024} at stride 128, and
    seqlen 16384 across corpora — each is a handful of new registry names, not a new
    labelled pool.

30. THE LABEL-NOISE FLOOR, AND A COST-AWARE TIE-BREAK. (2026-09-15)
    Question: how much of a metric's measured regret is the metric's fault, and how
    much is RULER@50 label noise that NO metric could get under?

    PER-ARCH LABEL NOISE (13-task mean, 50 samples/task):
      Qwen  exact, from 650 per-example rows/arch   median SE 1.20 pts
            split-half check sd(yA-yB)/2            0.98 pts
            binomial upper bound sqrt(sum p(1-p)/n)/13  1.43  -> bound is 20% conservative
            labels reproduce from the dumps to 0.000 pts (data sound)
      Llama binomial upper bound only                1.36 pts (exact likely ~1.13)
      Llama's 16K RULER predates per-example dumping (only scores.json); its 32K/64K
      runs have dumps. So every Llama floor below is an UPPER bound.

    THE FLOOR = measured regret of a PERFECT metric (knows true RULER) when scored
    against labels this noisy, with the recommender's own band/front definitions.
                                               band   front
      Qwen  parametric, exact SE               0.34   0.44
            same, truth de-noised first        0.37   0.48
            empirical split-half, n=25 vs n=25 0.62   0.64   (half-size labels: higher)
            parametric, binomial bound         0.50   0.67
      Llama parametric, binomial bound       <=0.39 <=0.50
      best measured (search-legal):
      Qwen  gov_jsd_pp512_s128_sl16384         0.85   1.04
      Llama gov_jsd_pp512_s128_sl16384 (band)  1.10   1.22
            gov_jsd_pp128_s32_chat (front)     1.20   1.18
    => ~35-45% of the best metrics' measured regret is label noise; ~0.5 pts (Qwen)
       and >=0.7 pts (Llama) above the floor is REAL metric imperfection.

    WHAT THIS SAYS ABOUT THE NEXT STEPS
      * Better SIGNAL is still worth pursuing: 0.5-0.7 pts of real headroom exists.
        (mini-RULER's 0.42 on the top-5 pool is floor-level, consistent with that.)
      * Finer RANKING of the current candidates is not: the top candidates differ by
        0.1-0.3 pts, below the ~0.35-0.5 floor, and resolving that needs more RULER
        samples per arch AND more archs. Don't pay for it; break ties by cost.
      * Every decision between two archs whose RULER differ by < ~1.2 pts is a coin
        flip even for the benchmark itself.

    COST-AWARE TIE-BREAK (utils/bench_calib.py::recommend_search_metric). A candidate
    is TIED with the bagged best if its paired-bootstrap 95% CI vs the best contains 0
    on BOTH band (per memory box) and front (per budget) AND its full-data objective
    is within tie_tol=0.3 pts (~ the floor). Among the tied, the CHEAPEST
    (n_sample x seqlen) wins. On Llama chat-only this turned the flip-flopping bagged
    pick gov_jsd_pp512_s128_chat_sl16384 (13.7 s/arch) into gov_jsd_pp128_s32_chat
    (6.9 s/arch, 3 tied) — also the better one on full-data front AND band. Every
    recommendation now reports its own label-noise floor (exact where dumps exist,
    flagged as an upper bound where they do not) and the tie set with the reason.

    FINAL RECOMMENDATIONS after the 2026-09-14 chat sweep landed (400/400 jobs, both
    pools 200/200, 0 error rows), chat only, 14 candidates each, tie-break on:
      model  bagged best (13.7 s/arch)         tied  RECOMMENDED (6.9 s/arch)  front band  floor f/b
      Llama  gov_jsd_pp512_s128_chat_sl16384    3    gov_jsd_pp128_s32_chat    1.18  1.20  <=0.55/0.40
      Qwen   gov_jsd_pp512_s128_chat_sl16384    4    gov_jsd_pp128_s128_chat   1.03  1.21   0.45/0.35
    Qwen's pick is a NEW metric from this sweep and replaces wt2_jsd_pp512_s128_chat
    (27.4 s/arch, front 1.27 / band 1.57): better on both objectives at a quarter of
    the cost. It trades band for front against its bagged best (band 1.21 vs 0.89,
    front 1.03 vs 1.10) — inside the tie rule, but a real trade to be aware of.
    The two models now agree on corpus, window, chat and length (gov_report, 128-token
    window, chat, 8192) and differ ONLY in stride: Llama 32, Qwen 128.
    Neither objective has stage-1 per-axis archives yet, so METRIC_TASK=auto: needs
    wbits + eff_kvbits stage-1 searches first, for both models.

29. PER-MODEL METRIC SELECTION IS NOW A PRE-SEARCH PIPELINE STEP. (2026-09-14)
    If the objective differs per model (findings 25/28) the choice has to be
    automatic and happen before search, not be a hand analysis. Implemented in
    utils/bench_calib.py (torch-free, runs on the host):
        python -m utils.bench_calib --recommend save/correlation/<pool> [--chat_only]
            -> save/metric_recommend/<pool>.json
        METRIC_TASK=auto:save/correlation/<pool>     (any of the 5 search scripts)
            -> scripts/metric_task.sh resolves it to a plain registry name
    Design, each point backed by a finding here:
      * objective = FRONT + BAND regret, RULER pts (28: band alone chose gov_jsd for
        Qwen — best in-band, worst front)
      * candidates = metric_specs.task_knobs(require=loss, no key-token), the exact
        check the search scripts enforce (also rejects custom loaders)
      * measured regret only, no loading heuristics (24: 3/3 point predictions wrong)
      * BAGGED over 40 memory-stratified split-halves, reported regret is the
        HELD-OUT half (26: best-of-N on the same boxes overfits ~0.4 pts)
      * warns below 65 labelled archs (27), on >10 candidates with <125 archs (26),
        and when the pick wins fewer than half the splits
    resolve fails the job loudly if the recommendation is missing, was made for
    another model, or the registry definition of the chosen name has changed since.
    metric_task_stamp records the resolved name AND "source": "auto:<pool>".
    Tested end to end from the ports' host CWD: both pools resolve, wrong-model and
    missing-recommendation stop with a message, plain names are unchanged.

    FIRST RECOMMENDATIONS (chat only, BEFORE the 2026-09-14 chat sweep lands — re-run
    --recommend once it does, the 8 new chat metrics are picked up automatically):
      Llama  gov_jsd_pp128_s32_chat    held-out 1.53 (p10 0.90, p90 2.13), 15/40 splits
      Qwen   wt2_jsd_pp512_s128_chat   held-out 1.35 (p10 0.96, p90 1.94), 23/40 splits
    Held-out numbers are from 100-arch halves, so slightly pessimistic vs 200 archs.
    CONSEQUENCE: Llama's pick is not the objective its stage-1 archives were searched
    with, so METRIC_TASK=auto: needs NEW stage-1 per-axis searches for Llama
    (iter/second_search.sh's lookup correctly reports none). Qwen's pick,
    wt2_jsd_pp512_s128_chat, already has a Qwen-side protocol match only if Qwen
    stage-1 was run on it — check before launching.
    GOTCHAS hit while building it: correlation campaign dirs are ROOT-owned (Docker),
    so the recommendation cannot live inside the pool; and piping a failing python
    step hides its traceback ABOVE the block-buffered table (stderr is unbuffered).

28. FOR THE SEARCH PHASE, BAND REGRET IS THE WRONG OBJECTIVE — USE FRONT
    REGRET, WHICH NEEDS BOTH GLOBAL AND LOCAL RANK CORRELATION. (2026-09-14)
    Band regret (findings 2-27) scores a metric inside a +-0.5% memory box. But
    search.py / second_search keep a Pareto front over (loss, comp) across the
    WHOLE space, and the deployable pick is "lowest loss among archs that fit the
    budget". So score that directly:
        front regret(b) = max RULER over {mem <= b}
                          - RULER of argmin(metric) over {mem <= b}
    averaged over 17 budgets (memory quantiles 0.15..0.95). A metric that ranks
    well inside a box but mis-orders archs ACROSS capacities builds a wrong front.

      search-legal metrics          Llama (35)          Qwen (38)
      global tau range              0.61-0.92           0.69-0.91
      local  tau range              0.06-0.68           -0.01-0.75
      corr(band, FRONT regret)      +0.964              +0.849
      R2(front ~ local)             0.860               0.569
      R2(front ~ local + global)    0.863               0.679   <- global matters
    LLAMA: local is sufficient; front and band agree.
    QWEN: global adds real signal, and the metrics that won band regret are the
    ones that lose the front:
        gov_jsd (full-seq)   band 0.65 (BEST)   FRONT 2.74   global tau 0.735
        gov_jsd_pp512_s128_sl16384  band 0.85   FRONT 1.04   global tau 0.905
    => WITHDRAWN: finding 25/26's Qwen recommendation gov_jsd / wt2_jsd_s512.
       They are locally excellent and globally poor.

    THE STRIDE RESULT OF FINDING 25 LARGELY DISAPPEARS UNDER FRONT REGRET:
      gov_jsd_pp512_s*    s32   s64  s128  s256  s512
        Llama band       2.23  1.29  1.16  2.16  2.93
        Llama FRONT      2.79  1.76  1.22  2.46  2.25
        Qwen  band       2.03  1.69  1.43  0.79  0.76   <- "monotone to 512"
        Qwen  FRONT      1.31  1.31  1.33  1.65  1.80   <- flat to 128, then worse
        Qwen  global tau 0.834 0.857 0.902 0.791 0.744
    Large strides improve Qwen's in-box ranking but DESTROY global order
    (tau 0.902 -> 0.744), so they win narrow boxes and lose the front. Under the
    search-relevant objective, stride ~128 is at or near optimal on BOTH models.
    (Front-regret CIs are wide — 17 correlated cumulative budgets — none of the
    s128->s512 front differences is significant; read this as "s512 is no longer
    better on Qwen", not as a new per-model optimum.)

    BEST BY FRONT REGRET (these are good on both global and local tau):
      Llama  gov_jsd_pp128_s32_chat       FRONT 1.18  band 1.20  glob .919 loc .676
             gov_jsd_pp512_s128           FRONT 1.22  band 1.16  glob .837 loc .643
      Qwen   gov_jsd_pp512_s128_sl16384   FRONT 1.04  band 0.85  glob .905 loc .754
             nqa_jsd_pp512_s128           FRONT 1.17  band 0.99  glob .887 loc .700
             wt2_jsd_pp512_s128_chat      FRONT 1.27  band 1.57  glob .900 loc .716
    recommend_metric() (finding 26) scores band regret and should be switched to
    front regret — or a blend, since post-search ALSO picks in-band — before it is
    used to choose a search-phase objective.

27. IS THE W-KV TRADEOFF WORTH UNDERSTANDING? YES — NOT FOR ACCURACY, FOR
    SAMPLE EFFICIENCY. This partly rehabilitates the loading framework that
    finding 24's scorecard demolished.
    Two nested-CV selectors over the same search-legal candidate pool:
      THEORY    : pick the metric whose loading is closest to RULER's own
      EMPIRICAL : pick the metric with the lowest measured in-box regret
    At FULL data (38 inner boxes) they tie — Llama 1.37 vs 1.59, Qwen 0.85 vs
    0.65, neither difference significant. So theory buys no asymptotic accuracy.

    But the LEARNING CURVES are very different (20 resamples per point):
       boxes  ~archs |  Llama THEORY  EMPIRICAL |  Qwen THEORY  EMPIRICAL
           2      15 |       1.71       2.25    |      1.12       1.69
           4      25 |       1.34       2.27    |      1.19       1.34
           8      45 |       1.42       1.94    |      0.97       1.15
          12      65 |       1.40       2.00    |      1.00       0.90
          24     125 |       1.38       1.73    |      0.83       0.74
          38     195 |       1.37       1.59    |      0.85       0.65
    THEORY converges by ~4 boxes (~25 labelled archs) and is FLAT thereafter.
    EMPIRICAL needs 12-24 boxes (~65-125 archs) just to catch up, and only
    overtakes on Qwen past ~65.

    WHY: loading is a CORRELATION over the 10 archs in a box — a smooth,
    low-variance statistic. Regret is an ARGMIN — discrete, high-variance, and
    it throws away everything except which arch won. With 25 labelled archs the
    argmin is mostly noise; the correlation is already stable.

    => THE RULE. Labelling budget decides which selector to use:
         < ~65 labelled archs  -> use THEORY (loading match). Llama 1.34 vs
                                  2.27 at 25 archs is a 0.9-pt gap.
         > ~125 labelled archs -> use EMPIRICAL (measured regret).
         in between            -> they are within noise; prefer EMPIRICAL,
                                  it has no modelling assumption.
    This REVISES finding 26's recipe: its "~100 archs then nested-CV on regret"
    is right only if you can afford 100. At 25 archs — one afternoon of RULER —
    the loading match gets you most of the way, and that is the regime a NEW
    model starts in.
    It does NOT revive loading as a PREDICTOR of which named metric wins
    (finding 24: 3/3 point predictions failed). It is a better ESTIMATOR under a
    small sample, which is a different and narrower claim.

26. AUTOMATING METRIC SELECTION — what works, what it costs, and when it is a
    BAD idea. Implemented as auto_select_metric() in this file. Nested: an outer
    loop holds out one budget box, an inner loop picks the metric by lowest mean
    in-box regret on the REMAINING boxes, and the held-out box scores it. So the
    number below is what you would actually get, never the hindsight best.

    WHY rank by measured regret and not by any of the theory: finding 24's
    scorecard. Every loading-based point prediction failed (3/3). Measured in-box
    regret with a bootstrap has never misled.

      candidate pool                     Llama                Qwen
      incumbent wt2_jsd_pp128_s32         6.18                5.41
      fixed default gov_jsd_pp512_s128    1.16                1.43
      AUTO, all 35-38 search-legal        1.59 (+0.42 ns)     0.65 (-0.78 SIG)
      AUTO, 1-SE cheapest-within-1SE      1.65 (+0.48 ns)     0.65 (-0.78 SIG)
      AUTO, 6-name stride ladder          1.43 (+0.26 ns)     0.65 (-0.78 SIG)
      hindsight best                      1.10                0.65

    (a) IT IS A LARGE WIN WHERE THE DEFAULT IS WRONG AND HARMLESS WHERE IT IS
    RIGHT. Qwen -0.78 SIG (it finds gov_jsd, 39/39); Llama +0.26 ns with the
    constrained pool. Net: safe to always run.

    (b) CONSTRAIN THE CANDIDATE POOL. All-35 selection on Llama costs +0.42
    because best-of-35 over 38 noisy boxes overfits — it picks the default in
    37/39 boxes but its 2 switches are ~9 pts each. Cutting to a 6-name a-priori
    ladder (gov_jsd_pp512_s{32,64,128,256,512} + gov_jsd) halves the damage
    (+0.42 -> +0.26) and costs Qwen nothing. Selection VARIANCE, not bias, is
    the enemy. The 1-SE rule does NOT help (it also picks the default 37/39 and
    loses on the same switches) — pool size is the lever, shrinkage is not.

    (c) HOW MUCH LABELLED DATA. Inner-box learning curve (subsampled folds):
        inner boxes     2      4      8     16    all 38
        Llama         2.67   1.66   1.75   1.77   1.59
        Qwen          1.32   1.47   1.01   0.68   0.65
      Qwen converges at ~16 boxes; Llama is flat from 4 (nothing to find). A box
      is 10 archs at stride 5, so 16 boxes ~ 85-100 labelled archs.

    THE DEPLOYABLE RECIPE, priced:
      1. label ~100 archs with RULER@16384        ~48 GPU-h per model (28.6 min/arch)
      2. measure a 6-name ladder on them           ~1.2 GPU-h (6 x 6.9 s x 100)
      3. nested-CV pick by mean in-box regret      free
      4. run the 11,000-arch search with it        21 GPU-h at 6.9 s/arch
    Step 1 dominates and is one-off per (model, deployment config). Against it:
    searching with the incumbent costs 86 GPU-h AND leaves 6.18 pts on the table.
    So the labelling pays for itself the first time.

    WHEN NOT TO BOTHER: if a sibling model already has a labelled pool and the
    two share a deployment config, just reuse its metric — finding 25 says the
    cross-model penalty is 0.67-1.77 pts, which is less than the 5 pts the
    incumbent costs. Label only when that penalty matters.

25. THE QWEN SWEEP LANDED (200 jobs, 20 metrics, 2026-09-14) AND IT OVERTURNS
    FINDING 23: THE STRIDE OPTIMUM IS PER-MODEL. Same sweep, both pools:

      gov_jsd_pp512_s*   s32    s64   s128   s256   s512
        Llama           2.23   1.29   1.16   2.16   2.93   <- U, min at 128
        Qwen            2.03   1.69   1.43   0.79   0.76   <- MONOTONE to 512
      wt2_jsd_pp512_s*
        Llama           3.86   2.91   1.50   2.23   3.18   <- U, min at 128
        Qwen            4.28   2.47   1.67   0.91   0.88   <- MONOTONE to 512

      Llama s128 -> s512:  gov +1.77 SIG,  wt2 +1.68 SIG   (much worse)
      Qwen  s128 -> s512:  gov -0.67 SIG,  wt2 -0.79 SIG   (much better)

    WITHDRAWN from finding 23: "the optimum sits AT stride == residual_length
    (128) on both corpora". True on Llama, FALSE on Qwen — Qwen keeps improving
    to 512, the largest stride measured, with no interior minimum. The eviction
    boundary is not a universal optimum; it was a Llama coincidence.

    *** THIS IS THE FIRST MEASURED CASE FOR PER-MODEL METRICS. *** Cross-model
    cost, both directions significant:
      Llama on its own optimum (s128) 1.16 -> on Qwen's (s512) 2.93  (+1.77 SIG)
      Qwen  on its own optimum (s512) 0.76 -> on Llama's (s128) 1.43  (+0.67 SIG)
    Finding 21/22 said "one shared metric, the gap is only 0.3-0.5 pts". That
    was measured before the sweep existed and is now wrong: the gap is 0.67-1.77
    pts and significant in both directions. USE stride 128 FOR LLAMA AND 512 FOR
    QWEN.

    The loading framework finally gets a DIRECTIONAL prediction right (Qwen's
    target +0.654 >> Llama's +0.210, so Qwen should want more stride — it does).
    That does not undo finding 24's scorecard: the framework predicts DIRECTION
    across models but still cannot pick the winning metric within a model.

    NEW CORPORA (the 2026-09-14 additions) — narrativeqa JSD PAYS OFF ON QWEN:
      nqa_jsd_pp512_s128      loading +0.570  regret 0.99   (gov 1.43, -0.44 SIG)
      qmsum_jsd_pp512_s128    loading +0.587  regret 1.37
      nqa_jsd_pp512_s128_sl16384                     1.33
    narrativeqa beats gov_report at matched protocol on Qwen, as predicted from
    its PPL twin being the best Llama proxy. Both cost 6.9 s/arch. NOTE the
    Llama pool has no nqa_jsd yet (the 3 new names were only run on Qwen) — so
    the Llama side of this is still untested.

    TOP-5 SEARCH-LEGAL, now that both pools are complete:
      Llama                          s/arch  regret | Qwen              s/arch regret
      gov_jsd_pp512_s128_sl16384      13.7    1.10  | wt2_jsd_s512       27.4   0.65
      gov_jsd_pp512_s128               6.9    1.16  | gov_jsd             6.9   0.65
      gov_jsd_pp128_s32_chat           6.9    1.20  | gov_jsd_lt128       6.9   0.65
      gov_jsd_pp512_s64                6.9    1.29  | gov_jsd_pp512_s512  6.9   0.76
      wt2_jsd_pp512_s128              27.4    1.50  | gov_jsd_s512        6.9   0.79
    Qwen's winners are the FULL-SEQUENCE / no-answer-window metrics that are
    near the BOTTOM on Llama — the same per-model reversal, seen from the other
    end. Qwen's best (0.65) is now below Llama's best (1.10) and close to
    mini-RULER's 0.42.

24. CONSTRUCTING THE LOADING DIRECTLY (zero-GPU blend) — WORKS ON QWEN, NOT ON
    LLAMA. And the loading framework should now be DOWNGRADED to descriptive.
    Idea: instead of searching protocol space for a metric whose loading matches
    the target, BUILD one. eff_kvbits has loading +1.0 by construction and costs
    nothing (get_net_info), wbits has ~-1.0, so
        score = a * z(-metric) + (1-a) * z(partner),  argmax
    spans the whole loading range from one measured metric. Base
    gov_jsd_pp512_s128, alpha swept 0..1 in 0.05, LEAVE-ONE-WINDOW-OUT CV (alpha
    chosen on the other 38 boxes) + paired bootstrap:

      model  partner        in-sample best      CV    vs plain      verdict
      Llama  + eff_kvbits   a=0.95 -> 1.11    1.51    +0.35 ns      no gain
      Llama  + (-wbits)     a=0.95 -> 1.14    1.59    +0.43 SIG     WORSE
      Qwen   + eff_kvbits   a=0.65 -> 0.52    0.72    -0.71 SIG     REAL GAIN
      Qwen   + (-wbits)     a=0.95 -> 0.74    0.93    -0.50 SIG     gain
      (plain gov_jsd_pp512_s128: Llama 1.16, Qwen 1.43)

    QWEN: the eff_kvbits blend is a genuine, CV-verified, zero-GPU improvement,
    1.43 -> 0.72. Note the in-sample 0.52 was OPTIMISTIC by 0.20 — that gap is
    exactly the alpha-selection overfit the CV removes, and it is why the
    in-sample sweep must never be quoted. CI [-1.43,-0.01] only just excludes
    zero, so treat it as promising rather than settled.
    LLAMA: nothing helps. Its plain metric is already near target (+0.335 vs
    +0.210) and BOTH partners move it away or add noise.

    *** THE FRAMEWORK'S SCORECARD — read this before trusting it again ***
    Confirmed (broad patterns):
      * loading rises monotonically with stride, both corpora, both models (22)
      * regret is U-shaped in stride; overshooting is real and costly (23)
      * chat raises loading in 6/6 Llama pairs and 4/4 Qwen pairs
    REFUTED (every point prediction it has made):
      * "s64 beats s128 on Llama"        -> s64 is WORSE (+1.40 SIG)      (23)
      * "chat helps Qwen more than Llama" -> helps LESS (-0.17 ns vs -0.64 SIG)
      * "(-wbits) blend helps Llama"      -> significantly WORSE (+0.43)
    And |loading - target| is not a sufficient statistic: gov s64 has the
    smallest gap of five strides yet is not the best (23).
    => Use loading to EXPLAIN why a metric family behaves as it does. Do NOT use
       it to predict which specific metric wins — that has failed 3 for 3.
       Rank candidates by measured in-box regret with a bootstrap, full stop.

23. THE STRIDE SWEEP LANDED (200 jobs, Llama, 2026-09-14). U-SHAPE CONFIRMED,
    MY SPECIFIC PREDICTION REFUTED. Window fixed at 512, stride swept:

      stride   wt2 loading  |gap|  regret | gov loading  |gap|  regret
         32       -0.402    0.612   3.86  |    -0.056    0.266   2.23
         64       -0.061    0.271   2.91  |    +0.124    0.086   1.29
        128       +0.321    0.111   1.50  |    +0.335    0.125   1.16
        256       +0.602    0.392   2.23  |    +0.507    0.297   2.16
        512       +0.687    0.477   3.18  |    +0.567    0.357   2.93

    CONFIRMED: loading rises MONOTONICALLY with stride on both corpora, and
    regret is U-SHAPED with an interior minimum. Overshooting is real and costly
    (s512 is 2x the regret of s128 on both). Finding 10/22's "match the target,
    do not maximise the KV sensitivity" survives a prospective test — the two
    over-stride points were measured to check exactly this and they behaved as
    predicted.

    REFUTED: finding 22 predicted s64 would BEAT s128 on Llama, because
    pp512_s128's loading (+0.321) overshoots the +0.210 target while s64 should
    sit nearer it. Measured: wt2 1.50 -> 2.91 (delta +1.40, CI [+0.06,+3.08],
    significant IN THE WRONG DIRECTION); gov 1.16 -> 1.29 (+0.12, ns). The
    optimum is stride 128 on BOTH corpora.

    WHY THE PREDICTION FAILED — |gap| is NOT a sufficient statistic:
      gov s64 has the SMALLEST gap of all five (0.086) yet is not the best
      (1.29 vs s128's 1.16); wt2 s64 has a smaller gap than s256 (0.271 vs
      0.392) yet WORSE regret (2.91 vs 2.23).
    So loading-gap explains the broad U but not the fine ordering. Something
    else distinguishes strides at equal gap — plausibly that below stride 128
    the FP residual buffer makes the measurement noisier as well as biased
    (fewer chunks actually see a quantized cache), but that is untested.

    THE SIMPLER READING THAT SURVIVES EVERYTHING: the optimum sits AT
    stride == residual_length (128) on both corpora. That is the eviction
    boundary from utils/eval.py::eval_loss + KIVI — below it each chunk's own
    recent context is still FP, above it you start scoring tokens whose whole
    context is stale relative to deployment. Use stride = residual_length.
    NOTE this makes the recommendation robust but ties it to residual_length;
    if the deployment residual_length ever changes, re-sweep.
    The predicted "kink" (loading flat past 128) is only PARTLY there — loading
    decelerates (wt2 +0.321/+0.602/+0.687, gov +0.335/+0.507/+0.567) but keeps
    climbing, so eviction is not the whole mechanism either.

22. STRIDE IS A DIAL ON THE W->KV LOADING, AND |loading - target| IS THE WHOLE
    STORY. Measured on both 200-arch pools (memory box, 39 windows). Loading is
    corr(signal, t) with t = (z_eff_kvbits - z_wbits)/sqrt2 inside each box —
    "how strongly does this signal prefer budget moved from weights to KV",
    sign-flipped so + always means "prefers KV". The metric is sign-normalised;
    argmin picks the arch the metric likes best.

      Llama   RULER target loading +0.210        Qwen  target +0.654
      metric                 stride  loading |gap| regret | loading |gap| regret
      wt2_jsd_pp32_s8             8   -0.743 0.953  13.00 |  -0.394 1.048   9.17
      wt2_jsd_pp128_s32          32   -0.605 0.815   6.18 |  -0.131 0.786   5.41
      wt2_jsd_pp512_s32          32   -0.402 0.612   3.86 |  -0.014 0.668   4.28
      wt2_jsd_pp512_s128        128   +0.321 0.111   1.50 |  +0.529 0.125   1.67
      gov_jsd_pp32_s8             8   -0.259 0.469   3.93 |  +0.156 0.498   3.65
      gov_jsd_pp128_s32          32   -0.088 0.298   2.23 |  +0.327 0.327   2.22
      gov_jsd_pp512_s32          32   -0.056 0.266   2.23 |  +0.407 0.247   2.03
      gov_jsd_pp512_s128        128   +0.335 0.125   1.16 |  +0.576 0.078   1.43
    Loading rises MONOTONICALLY with stride on both models and both corpora, and
    |gap| orders regret almost perfectly within each corpus. This unifies
    findings 4/16b/17/21: corpus and length set the OFFSET, stride sets the
    SLOPE, and what matters is landing on the target — not maximising KV
    sensitivity (finding 10's "match, don't maximise", now with the dial named).

    MECHANISM (utils/eval.py::eval_loss + KIVI residual_length=128): the answer
    span is fed in chunks of `stride`; the newest 128 cache tokens stay FP. At
    stride 8-32 each chunk's own recent context is still FP, so the metric barely
    feels KV quantization -> loading stays negative. At stride 128 the previous
    chunk is evicted and quantized before the next is scored -> loading jumps
    positive. The jump is between 32 and 128 on BOTH models, i.e. at
    stride == residual_length, exactly as the mechanism predicts.

    FALSIFIABLE PREDICTION for the 2026-09-13 stride sweep (64/256/512):
      * Llama wants +0.210 and pp512_s128 already gives +0.321 (OVERSHOOT), so
        stride 64 should land nearer the target and BEAT s128 on Llama.
      * Qwen wants +0.654 and pp512_s128 gives +0.529 (UNDERSHOOT), so stride
        256 should beat s128 on Qwen.
      * loading(s64) should sit between loading(s32) and loading(s128), and
        loading(s256)/loading(s512) should flatten (the buffer is already fully
        evicted past 128) -> a KINK, not a ramp.
    If s64 does NOT beat s128 on Llama the "match the target" model is wrong and
    only "more stride is better" survives. The sweep is on Llama only; a Qwen
    mirror is needed for the second prediction.

    PER-MODEL METRICS? The two targets really do differ (+0.21 vs +0.65) and no
    single stride hits both. But the measured cost of sharing is small:
    pp512_s128 is 0.111 off on Llama and 0.125 off on Qwen, and its regret
    (1.50 / 1.67) is within ~0.7 pts of the best metric found on either pool
    (0.82 Llama / 0.65 Qwen, both best-of-N and so optimistic). Recommendation:
    ONE shared metric (gov_jsd_pp512_s128 / wt2_jsd_pp512_s128) until the stride
    sweep shows a per-model stride is worth more than ~0.5 pts.

21. DOES ANY OF THIS TRANSFER TO QWEN? Mostly yes — the headline fix and the
    corpus effect replicate; the WINDOW and LENGTH effects are Llama-specific.
    Both 200-arch pools, memory box = 10 near-iso-mem archs, 39 boxes, paired
    bootstrap. (Qwen has 66 proxies vs Llama's 95 — no chat/key-token variants
    and none of the 2026-09 additions, which were measured on Llama only.)
      in-box RULER spread: Llama 23.9 pts, Qwen 29.9 pts

      claim                            Llama            Qwen            verdict
      incumbent -> pp512_s128      6.18->1.50 SIG   5.41->1.67 SIG   REPLICATES
      corpus wt2@2048 -> gov@2048  6.18->4.11 SIG   5.41->2.61 SIG   REPLICATES
      n_sample 8 -> 128            -0.08 ns         -0.31 ns         REPLICATES (no effect)
      JSD -> PPL                   +0.36 ns         +0.30 ns         REPLICATES (no effect)
      STRIDE 32->128 (wt2 @w512)   -2.35 SIG        -2.61 SIG        REPLICATES
      STRIDE 32->128 (gov @w512)   -1.07 ns         -0.60 SIG        replicates (direction)
      WINDOW 128->512 (wt2 @s32)   -2.33 SIG        -1.13 ns         LLAMA ONLY
      WINDOW 128->512 (gov @s32)   -0.00 ns         -0.19 ns         no effect on either
      LENGTH gov@2048 -> gov@8192  -1.88 SIG        -0.40 ns         LLAMA ONLY

    => STRIDE is the lever on both models; the answer WINDOW and the calibration
       LENGTH are not. That reorders findings 17c/20, which credited the window
       with +11 deg on Llama data alone — the window and stride were confounded
       there (pp128_s32 -> pp512_s128 moves both). Separating them shows stride
       carries it. Mechanism (utils/eval.py::eval_loss): the answer span is fed
       in chunks of `stride` and KIVI keeps the newest residual_length=128 tokens
       in FP, so stride<128 leaves each chunk's own recent context UNQUANTIZED
       and hides the KV error; stride>=128 evicts the previous chunk before it is
       scored. Predicts a KINK at stride == residual_length — the 2026-09-13
       stride sweep (64/256/512 on both corpora, 200 archs) tests exactly that.

    THE TWO MODELS WANT DIFFERENT AMOUNTS OF KV, which is why one metric cannot
    be optimal for both. W->KV tradeoff loading (finding 16b; +1 = pure "more KV
    is better"):
                                   Llama      Qwen
      RULER itself (the TARGET)   +0.210    +0.654
      wt2_jsd_pp128_s32 (CURRENT) -0.605    -0.131
      wt2_jsd_pp512_s128          +0.321    +0.529
      gov_jsd_pp512_s128          +0.335    +0.576
    Qwen's RULER is FAR more KV-driven (+0.65 vs +0.21). The incumbent is on the
    wrong side of zero for both, badly so on Llama. pp512_s128 OVERSHOOTS on
    Llama (+0.32 vs +0.21) and UNDERSHOOTS on Qwen (+0.53 vs +0.65) — it is
    closer than the incumbent on both, and optimal for neither. A per-model
    metric choice is therefore worth something in principle; the measured regret
    gap between pp512_s128 and the best available is only 0.3-0.5 pts, so it is
    not worth a per-model search today.

20. THE FULL SEARCH-METRIC MENU, AND WHETHER ONE METRIC CAN SERVE BOTH AXES.
    All 29 registry metrics that `--loss_only` accepts (task metric=loss, no
    key-token, no custom loader) AND have full 200-arch coverage, scored on both
    per-axis regimes of finding 19. In-box RULER spread: W-axis 76.0 pts,
    KV-axis 32.1 pts. Cost = n_sample x seqlen / 9550 tok/s (finding 18).

    WHICH KNOB DRIVES WHICH AXIS (marginal means over the 29; the design is
    UNBALANCED across knobs, so read these as hints and the within-family
    ladders below as evidence):
        seqlen  2048/4096/8192/16384   W 0.17/0.04/0.15/0.10   KV 1.83/1.20/0.97/0.80
        window  32/128/512/full-seq    W 0.07/0.10/0.09/0.41   KV 1.98/1.45/1.20/1.15
        corpus  gov / gsm8k / wt2      W 0.12/0.44/0.17        KV 1.13/1.18/1.80
        n_sample 4 / 8 / 128           W 0.03/0.16/0.16        KV 1.63/1.03/1.74
    W axis: ONLY full-sequence is bad (0.41 vs 0.07-0.10) — i.e. use any
    answer-phase metric and stop thinking about it. KV axis: seqlen is the
    dominant knob and is monotone (1.83 -> 0.80), corpus second (a long-DOCUMENT
    corpus is worth 0.67), n_sample non-monotone = confounded with seqlen, not a
    real effect. Clean within-family ladder, gov_jsd_pp128_s32 with only the
    calibration length changing: sl2048 2.41 -> sl4096 1.12 -> sl8192 0.81 ->
    sl16384 0.92 (saturates at 8192, consistent with finding 17a).

    THE RANKINGS ARE NOT RESOLVED BY THIS DATA — say so. Paired bootstrap over
    the 39 windows: 14 of 29 metrics are statistically TIED with the KV-axis
    best (gov_jsd_pp32_s8, 0.43) and 15 of 29 with the W-axis best
    (gov_jsd_pp128_s32_n8_sl2048, 0.00). "Which single metric is best" is
    unanswerable here; "which are safe" is answerable.

    *** YES, ONE METRIC CAN SERVE BOTH AXES — 6 of 29 are tied with the best on
    BOTH. The incumbent is NOT one of them (it is in the W tie set, not the KV
    tie set), which is the whole problem in one line. ***

        metric                          s/arch    W-axis  KV-axis
        gov_jsd_pp128_s32_n8_sl4096        3.4      0.05     1.12   <- cheapest
        gov_jsd_pp128_s32_chat             6.9      0.03     1.00
        gov_jsd_pp128_s32_sl16384         13.7      0.09     0.92
        wt2_jsd_pp512_s128                27.4      0.02     0.88   <- free swap
        wt2_jsd_pp512_s128_chat           27.4      0.08     0.72
        gov_jsd_pp128_s32_n128_sl8192    109.8      0.05     1.06
        wt2_jsd_pp128_s32  (INCUMBENT)    27.4      0.02     2.82   W-tied, KV-NOT

    TWO DEPLOYABLE CHOICES:
      * ZERO-CHANGE: `wt2_jsd_pp512_s128` — same corpus, same n_sample=128, same
        seqlen=2048, therefore the SAME 27.4 s/arch as the incumbent (only
        last_tokens/stride differ, and finding 18 measured that the window is
        free). Tied-with-best on both axes. This is the _st128_pp512 arm that
        second_search_new ALREADY RAN (finding 18) and that both repo defaults
        already specify.
      * CHEAPEST: `gov_jsd_pp128_s32_n8_sl4096` — 8 x 4096 = 33k tok = 3.4
        s/arch, 8x CHEAPER than the incumbent, tied-with-best on both axes.
        Caveat: n_sample=8 (finding 18's surrogate-stability caveat applies).
    If you want per-axis specialisation anyway, finding 19's split still holds
    and buys a further 3-4x on the W axis; this finding says you do not have to.

    *** SCOPE CORRECTION (see finding 16): eff_kvbits is not the best available
    ranker, it is the best FREE one. The 50-arch pool's boxes ARE loss-top-5
    shortlists, and only 11 of the registry's 76 proxies were measured on them.
    On the full 200-arch pool with all 76 available, a single CV-chosen proxy
    ranking the WHOLE box beats it (1.41 vs 2.82 Llama-10). Finding 15's tables
    stand; the "beats every proxy" reading does not. ***

16b. CORRECTION TO THE "ANGLE" FRAMING OF FINDINGS 16-17 (measured 2026-09-10).
    The angle is the DIRECTION of a two-variable in-box fit
        z(signal) = a*z(wbits) + b*z(eff_kvbits) + residual ,  angle = atan2(b, a)
    i.e. the RATIO b/a, magnitude discarded (ranking is scale-invariant). It is
    NOT "eff_kvbits sensitivity" — that would be b alone. RULER's own fit is
    a=+1.18, b=+1.40 → it wants BOTH, slightly favouring KV, which is exactly
    why pure eff_kvbits (90 deg) fails as a standalone ranker (finding 15).

    THE PROBLEM: inside a memory box the two regressors are near-collinear BY
    CONSTRUCTION — at fixed memory, budget spent on W is budget not spent on KV.
        in-box corr(z_wbits, z_eff_kvbits) = -0.913  (worst box -0.998)
        design condition number             mean 10.0, max 32.6
        (global corr over all 200 archs is only +0.112 — this is a box effect)
    So the a/b SPLIT is ill-conditioned and the angle is the unstable part of
    the fit. Bootstrap over the 39 boxes, 2000 resamples:
        wt2_jsd_pp128_s32    27 deg   95% CI [13,  33]
        gov_jsd_pp128_s32    43 deg   95% CI [37,  48]
        gov_ppl_sl16384      62 deg   95% CI [54,  80]
        gov_ppl_pp512_s128   54 deg   95% CI [46, 107]   <- useless CI
    And it does NOT beat plain in-box Kendall tau at predicting regret
    (95 proxies): spearman(|angle-target|, regret) = +0.752 vs
    spearman(|in-box tau|, regret) = -0.832, and corr(|angle-target|, |tau|)
    = -0.886 — largely the SAME information, measured worse.
    => For RANKING metrics, use in-box tau. The angle was oversold as a
       discovery; it is a geometric re-description.

    WHAT TO USE INSTEAD FOR THE MECHANISM — the W->KV TRADEOFF LOADING. Since
    the box is ~1-D, the identified direction is t = (z_K - z_W)/sqrt(2)
    ("shift budget from weights to KV"); the sum is the near-null direction.
    corr(signal, t) is ONE well-conditioned number, and it says which way a
    metric pulls the allocation:
        RULER's own loading = +0.210   (+1 = pure "more KV", -1 = pure "more W")

        signal                       loading   |d| vs RULER   regret
        nqa_ppl_sl16384_pp512_s128    +0.190       0.020         0.82
        gov_ppl_sl16384_pp512_s128    +0.205       0.005         0.90
        gov_ppl_pp512_s128            +0.215       0.005         0.95
        wt2_ppl_pp512_s128            +0.214       0.004         1.04
        gov_jsd_pp128_s32             -0.088       0.298         2.23
        gov_ppl_pp2048_s512           +0.412       0.202         3.05
        gov_ppl_sl16384               +0.515       0.305         4.04
        wt2_jsd_pp128_s32 (CURRENT)   -0.605       0.815         6.18
    THE CURRENT OBJECTIVE HAS A NEGATIVE LOADING: at fixed memory it actively
    prefers archs that spent the budget on WEIGHTS, while RULER wants +0.21.
    That single number is finding 5's "re-price the KV cache" and finding 2's
    6.18-pt regret, stated without any ill-conditioned decomposition. The
    overshoot metrics of finding 17b sit on the other side (+0.41, +0.52):
    too much KV is its own failure, symmetric with too little.
    (This statistic also does not beat tau for ranking — spearman +0.733 — so
    it is for INTERPRETATION and for choosing which knob to turn, not for
    picking the metric. Findings 17a-17d stand: they are measured in REGRET
    with bootstrap CIs and never depended on the angle.)

16. WHY eff_kvbits LOOKED UNIQUE — AND THE ANGLE THAT EXPLAINS EVERY PROXY.
    Full 200-arch Llama pool, all 76 proxy columns, box = 10 near-iso-mem archs.
    At fixed memory an arch has essentially ONE degree of freedom: where the
    budget goes. So regress every signal, per box, on the standardised plane
    (z_wbits, z_eff_kvbits) and read off its ANGLE (0 deg = pure weights,
    90 deg = pure KV) plus the structural R2 (1 - R2 = variance orthogonal to
    the plane, i.e. text-sample noise).

      RULER's own in-box direction = +50 deg  (coef +1.18 W, +1.40 KV, R2 0.60)
      LongBench-E's                = +35 deg  (box 10) / +25 deg (box 30)

      metric                          angle  |d|  strR2  regret  +eff_kvbits
        wt2_jsd_pp32_s8                  19   31  0.858   13.00     6.05
        wt2_jsd_pp128_s32 (CURRENT)      27   23  0.743    6.18     4.27
        wt2_jsd_pp512_s32                33   17  0.582    3.86     3.42
        wt2_jsd_pp512_s128               56    6  0.447    1.50     2.15
        gov_jsd_pp128_s32_n4_sl2048      37   12  0.597    3.88     3.25
        gov_jsd_pp128_s32_n4_sl4096      38   12  0.603    2.89     2.21
        gov_jsd_pp128_s32_n4_sl8192      44    6  0.594    2.18     1.76
        gov_jsd_pp128_s32 (n8/sl8192)    43    7  0.604    2.23     1.92
        gov_jsd_pp128_s32_n128_sl8192    42    7  0.581    2.15     1.19
        gov_jsd_pp128_s32_chat           47    3  0.562    1.20     1.50
        gov_ppl_pp512_s128               54    4  0.504    0.95     1.80
        gsm8k_jsd_pp_s128               355   55  0.933   17.34     8.18
        * eff_kvbits                     90   40  1.000   10.26      —
      corr(|cos(angle, RULER)|, regret) = -0.69 (box 10) / -0.71 (box 30).

    THREE KNOBS, TWO OF WHICH ROTATE THE METRIC:
      answer window / stride  128_s32 -> 512_s128 rotates +13 deg (43 -> 56 gov,
                              27 -> 56 wt2). The single biggest lever.
      calibration seqlen      sl2048 -> 4096 -> 8192 rotates 37 -> 38 -> 44.
      n_sample                does NOT rotate (n4 44 / n8 43 / n128 42); it only
                              shrinks the sample noise (regret 2.18/2.23/2.15).
    Both rotating knobs do the same physical thing: they lengthen the span of
    decoding done against a QUANTIZED KV cache relative to the weight-only
    error, so the metric's KV coefficient grows. That is finding 4's protocol
    result with a number attached.

    eff_kvbits is the degenerate case: angle exactly 90 deg, structural R2
    exactly 1.0. It is the WORST-aligned signal in the table (|d| 40 deg) and
    the only noiseless one. Standalone over a whole box that costs 10.26 pts
    (it walks to the min-wbits corner — finding 5's interior optimum). What
    finding 15 measured is that after a loss shortlist has removed that corner,
    a 40-deg-off but noiseless signal beats a 5-deg-off but noisy one on 5
    candidates. NOTE the shortlist does NOT collapse the W axis — measured
    std(z_wbits)/std(z_eff_kvbits) stays 1.00/1.02 through loss-top5 — so the
    mechanism is corner-removal, not axis-removal.
    The +eff_kvbits column confirms the model: rank-averaging it IN helps every
    metric below ~45 deg (n128_sl8192 2.15 -> 1.19) and HURTS every metric above
    (gov_ppl_pp512_s128 0.95 -> 1.80). It is a rotation, and you can overshoot.

    THE HONEST RANKING (CV, best single proxy chosen leave-one-box-out, so no
    hindsight; target RULER):
                                        Llama-10  Llama-30  Qwen-10  Qwen-30
      loss wt2_jsd_pp128_s32 (CURRENT)      6.18      7.25     5.41     6.13
      loss-top5 -> argmax eff_kvbits        2.82      4.73     1.93     2.08
      CV best single proxy, WHOLE box       1.41      2.02     0.79     0.96
      chosen metric: gov_ppl_pp512_s128 38/39 (Llama-10), 12/12 (Qwen-30);
                     qmsum_ppl_s512 39/39 (Qwen-10).

    THE SHORTLIST IS THE BOTTLENECK, NOT THE RANKER. Regret ceiling of a
    K-shortlist = (box best) - (best arch the shortlist contains), Llama-10:
        K       loss-shortlist ceiling   eff_kvbits-shortlist ceiling
        3            2.89                      1.86
        5            1.66                      0.45
        8            0.11                      0.13
    A loss-top5 caps ANY ranker at 1.66 pts; an eff_kvbits-top5 caps it at 0.45.
    Reversing the two roles is strictly better than finding 15's rule:
        shortlist eff_kvbits-top5 -> rank by CV proxy   1.15 (Llama-10)
                                                        0.79 (Qwen-10)
        shortlist loss-top5       -> argmax eff_kvbits  2.82 / 1.93
    Caveat: at box=30 an eff_kvbits-top3 is TOO tight (ceiling 11.84 — all three
    land in the extreme-KV corner). Use K >= 5, or K >= box/6.

    DO WE NEED NEW PROXY METRICS? The registry already contains the right
    protocol; what it does not contain is that protocol at the DEPLOYMENT
    length. Measured: max seqlen anywhere in GROUPS is 8192, and the two
    rotating knobs are never combined at their best settings —
      gov_jsd_pp512_s128 / gov_ppl_pp512_s128   pp512_s128 but seqlen 8192
      gov_jsd_pp128_s32_n128_sl8192             sl8192, n128, but pp128_s32
    and RULER/post_search run at n_token 16384. Proposed additions, in order of
    expected value (each is a GROUPS entry + one METRIC_TASKS tuple, no new
    evaluator code):
      1. gov_jsd_pp512_s128_sl16384  (n_sample 8, seqlen 16384, min_seqlen 16384)
         — both rotating knobs maxed AT the deployment length. Extrapolating the
         seqlen rotation (37/38/44 for 2048/4096/8192) past 8192 is the one
         untested direction that should land ON RULER's +50 deg instead of
         approaching it from 43.
      2. gov_ppl_pp512_s128_n128_sl16384 — the PPL twin (no FP-teacher pass, so
         much cheaper) of the metric the CV already picks 50/51 times.
      3. A DECODE-DEPTH sweep at fixed corpus: pp1024_s256 / pp2048_s512. The
         angle is monotone in the window (19/27/33/56 deg) and nothing in the
         registry goes past 512 — the rotation may not have saturated.
    What is NOT worth adding: more corpora (gov/wt2/c4/qmsum/nqa all land within
    a few degrees once the protocol matches — corpus is worth ~2 deg, protocol
    ~30), more n_sample (does not rotate), and anything gsm8k-shaped (355 deg,
    i.e. ANTI-correlated with the KV axis: it is a short-CoT weights metric).

13. IS mini-RULER n=5 A SUBSET OF RULER n=50?  NO — 92.3% of its prompts are new.
    Measured, not inferred: 23 archs happen to have BOTH a surviving post_search
    n=50 per-example dump and an n=5 dump from the top-5 pool, so their
    input_sha256 sets can be compared directly.

      task                n=5 prompts also present in the n=50 set
      niah_single_1              115/115  = 100.0%
      the other 12 tasks           0/115  =   0.0%   (each)
      OVERALL                    115/1495 =   7.7%

    CAUSE — the 13 tasks share ONE RNG stream, and only the FIRST is safe.
    eval_ruler calls set_seed(seed) ONCE, then builds all 13 datasets in
    task_function order; every builder draws from the bare global `random`
    (prepare_niah.py lines 99/103/108/163/190/196: randint, choice,
    getrandbits, sample). So task k starts from an RNG state that depends on
    how much tasks 0..k-1 consumed — which is proportional to num_samples.
      * niah_single_1 is FIRST in task_function -> identical starting state in
        both runs -> its first 5 samples are literally the same -> 100% overlap.
      * every later task starts from a shifted stream -> 0% overlap.
    (The type_haystack='repeat' vs 'essay' split is a RED HERRING here:
    niah_single_1 matches because of its POSITION, not its haystack.)

    Consequences beyond nsample: the tasks are not independently seeded, so
    changing --ruler_task (dropping or reordering tasks) also redefines the
    prompts of every task after the change point, and a 13-task run is not
    per-task comparable with a 5-task subset. _prompt_set_sha is what makes
    this visible. A per-task re-seed inside the build loop would make tasks
    independent AND make n=5 a true prefix of n=50 (enabling a warm start).

    Mechanically: --ruler_sample is handed to the dataset BUILDER
    (utils/ruler.py: task_function[task](..., num_samples=nsample) then
    .shuffle(seed).select(range(nsample)) — note select(range(n)) keeps ALL n
    built samples, so the shuffle is a no-op on the SET). The builders consume
    the RNG per sample (prepare_niah.py: needle depth is
    `random.sample(DEPTHS, len(needles))` off the global RNG), so a 5-sample
    build and a 50-sample build walk different streams. niah_single_1 is the one
    task whose first 5 coincide.

    CONSEQUENCES
    * Finding 11's mini-RULER result is genuinely OUT-OF-SAMPLE. The 0.42-pt
      regret was scored against RULER@50 labels whose prompts the mini-RULER
      ranking had (92.3%) never seen. No leakage — the number is stronger than
      it looked, not weaker. The 7.7% that does overlap is niah_single_1, the
      easiest task (mean 0.946), which carries almost no ranking signal.
    * Runs at different n are NOT nested: n=5 then n=50 costs 55 prompts of
      generation, not 50. There is no warm start.
    * The earlier SUBSAMPLING estimate (finding: binary at n=5 -> ~1.03p, taken
      by scoring 5 of the existing 50) is a DIFFERENT experiment from the real
      n=5 run (0.42p) — different prompts, and also a different pool and box
      size (18 boxes of 30 vs 10 boxes of 5). Do not read the gap between them
      as evidence that fresh sampling is better; they are not comparable.

12. WHY does a 65-generation benchmark beat a JSD over thousands of tokens?
    Two mechanisms, measured on the 50 deployment archs (finding 11's pool).

    (a) BIAS vs NOISE — the primary reason.
        Proxies are DETERMINISTIC given the arch: correlation.py and post_search
        measured gov_jsd_pp128_s32 on the same arch and agreed to 4e-7. So a
        proxy's in-box misranking is 100% systematic BIAS, and no amount of
        compute removes it. mini-RULER is an UNBIASED estimate of the target, so
        its error is 100% sampling NOISE — which averages out across the 5-arch
        comparison, shrinks as 1/sqrt(n), and is exactly 0 at n=50 by
        construction. Measured (Qwen pool, box=30):
            n/task        2      3      5     10     50
            mini-RULER  2.21   1.60   1.06   0.57   0.00   <- descends to zero
            best proxy  1.22   1.22   1.22   1.22   1.22   <- flat: its bias floor
        In-box Kendall tau against the truth over the 50 archs: best proxy 0.46,
        mini-RULER at n=5 already 0.54.
        => For RANKING, bias is fatal and noise is cheap. You are comparing
           architectures, not estimating a value.

    (b) WHAT the bias is made of — partial, and honestly only partial.
        At a fixed memory budget the archs are nearly one-dimensional: within-box
        corr(wbits, eff_kvbits) = -0.899 (VIF 5.2), so W and KV are NOT
        separately identified — do not read a two-coefficient regression here.
        On that single W->KV allocation axis, Spearman vs eff_kvbits (proxies
        sign-flipped so higher = better):
            RULER@50 (the target)          +0.628
            gov_jsd_kt_pp512_s128_q7b      +0.814   regret 3.98  (OVER-tracks)
            gov_ppl_pp512_s128             +0.595   regret 2.79
            c4_ppl_pp512_s128              +0.537   regret 1.87
            mini-RULER n=5                 +0.482   regret 0.42
            wt2_jsd_pp128_s32 (CURRENT)    +0.089   regret 5.59  (nearly BLIND)
        The current objective is a 2048-token wikitext2 JSD: it barely feels the
        KV cache, so it is measuring a direction the in-box archs do not vary in.
        MATCHING the target's sensitivity beats MAXIMISING it:
            corr(rho, regret)            = -0.364
            corr(|rho - target|, regret) = +0.497
        i.e. over-weighting the KV axis (the key-token proxy) is as harmful as
        under-weighting it (wikitext2 JSD).
        CAVEAT: this axis explains the PROXIES' spread, not mini-RULER's win —
        mini-RULER is only mid-pack on |rho - target| (0.146) yet has 4x less
        regret than anything else. It wins by being unbiased about the whole
        function, not by tracking this one axis better.

11. MINI-RULER BEATS EVERY PROXY — measured on GPUs, not simulated.
    50 real deployment archs (10 post_search budgets x 5), joined to their
    RULER@50 labels by arch_sha8 (50/50 exact). Pool:
    save/correlation_top5/2609021500_Llama-3.1-8B-Instruct_..._top5_from_post_search
    Two fleets were run over it: 11 registry proxies, and RULER at
    --ruler_sample 5. Cross-check: correlation.py and post_search measure
    gov_jsd_pp128_s32 on the same arch to 4e-7 (independent entry points).

    ranking signal                      regret   picks best   cost/arch
      mini-RULER n=5   (MEASURED)        0.42p      7/10        2.5 min
      c4_ppl_pp512_s128                  1.87p      6/10        ~1 min
      wt2_ppl_pp512_s128                 2.04p      5/10        ~1 min
      qmsum_ppl_sl2048_pp128_s32         2.63p      6/10        ~1 min
      gov_jsd_pp128_s32_chat             2.66p      3/10        ~1 min
      gov_jsd_pp512_s128                 2.79p      5/10        ~1 min
      gov_ppl_pp512_s128                 2.79p      5/10        ~1 min
      gov_jsd_pp128_s32                  2.82p      3/10        ~1 min
      arch0 as deployed (bench-calib)    3.36p      2/10
      wt2_jsd_pp128_s32  (CURRENT)       5.59p      2/10        ~1 min
      ORACLE                             0.00p     10/10

    mini-RULER n=5 vs full RULER@50 across the 50 archs: Spearman 0.9902,
    mean |absolute error| 2.37 pts (n=5 sampling SE is ~3.6, so the ABSOLUTE
    number is poor while the RANKING is near-perfect — which is all selection
    needs).
    The pp512_s128 protocol family DOES win among proxies (1.87-2.79p vs the
    current objective's 5.59p), confirming finding 4 on the real archive. But
    a downsampled version of the target benchmark beats all of them by 4.5x.

    COST CORRECTION: the 11-metric proxy panel measures at 11.1 min/arch, not
    the ~2 min assumed in findings 9-10 (timed from the canary log: 664 s).
    mini-RULER n=5 is 2.5 min/arch — 4.4x CHEAPER than the panel AND better.
    A single well-chosen proxy is ~1 min/arch, still worse per minute.

    GOTCHA: --ruler_sample is passed to the dataset BUILDER, so n=5 GENERATES
    5 fresh prompts; it is NOT a subset of the n=50 set (_prompt_set_sha
    3716cf76... vs the s50 run's). All 50 archs share that one n=5 prompt set,
    so the comparison across archs is properly paired.

10. HOW TO ACTUALLY REDUCE REGRET — end-to-end procedures priced in GPU time.
    Box = 30 near-iso-memory archs; proxy ~2 min/arch, RULER ~29 min/arch.
    Proxy panel chosen leave-one-window-out; needle_* excluded (contaminated).

    procedure                                       Llama    Qwen   GPU/budget
    TODAY: rank box by loss, benchmark top-1         6.67p   3.38p      29 min
    TODAY + n=5: benchmark 5 by loss, keep best      3.82p   1.59p     145 min
    shortlist 12 by loss -> proxy-ens5 -> bench 1    1.58p   0.92p      53 min
    shortlist 12 by loss -> proxy-ens3 -> bench 1    2.55p   0.95p      53 min
    shortlist 30 (whole box) -> proxy-ens5 -> 1      1.83p   1.38p      89 min
    shortlist 12 by loss -> proxy-ens5 -> bench 2    0.50p   0.64p      82 min
    (box spread for reference: 34.9 / 40.1 pts)

    => The recommended rule beats the n=5 run at roughly ONE THIRD the cost and
       under half the regret. -n 5 is the expensive way to buy what a 24-minute
       proxy pass buys better.

    THREE RESULTS THAT CORRECT EARLIER CLAIMS IN THIS FILE:
    a) A RANDOM shortlist is WORSE than a loss shortlist at every K
       (Llama K=3: 8.30p random vs 5.17p loss; K=8: 4.78 vs 4.08). Finding 9
       showed loss is anti-informative among the top-5 of a tight box, and I
       over-generalised that to "loss is useless". It is not: loss is a poor
       FINE ranker but a good COARSE filter — globally tau -0.83 vs RULER, so
       it reliably excludes the bad tail.
    b) Consequently the best rule COMBINES them, and shortlisting to 12 BEATS
       running the proxy on the whole 30-arch box (1.58 vs 1.83 Llama, 0.92 vs
       1.38 Qwen). Loss and the proxy make different errors; loss filters,
       the proxy ranks.
    c) The residual is METRIC-SELECTION error, not a signal ceiling: an oracle
       that picked the best single registry metric per box would leave only
       0.13p (Llama) / 0.24p (Qwen). The registry already contains enough
       signal; we lose ~1.5p choosing which metric to trust.

    NEGATIVE RESULTS:
    * Adaptive effort ("only re-rank boxes where it matters") does NOT work.
      corr(in-box proxy spread, in-box RULER spread) = -0.240 on Llama but
      +0.504 on Qwen — opposite signs — and the regret relationship reverses
      too (low-spread boxes: 2.61p regret on Llama, 5.65p on Qwen). There is
      no cheap pre-test for whether a budget is worth the work; just run it
      everywhere, it is only 24 min.
    * Ensemble SIZE is unstable across models (Llama best at k=5: 1.81p, k=3
      2.79p; Qwen best at k=3: 0.89p, k=5 1.38p). With 18 boxes the CV cannot
      resolve k. Use k=5 as the compromise and do not tune it per model.

9. VALIDATED ON THE REAL DEPLOYMENT ARCHIVE (not the correlation pool).
   The post_search -n 5 run (10 budgets x 5 archs, Llama@16384, baseline_search
   26k-arch archive) measured 6 registry metrics on every benchmarked arch, so
   those 50 archs carry both proxies AND real RULER labels. Ranking the 5
   within each budget:
     ranking signal                mean regret  picked best  tau vs RULER
     gov_jsd_pp128_s32                2.82 pts     3/10        -0.300
     gov_ppl_pp128_s32                3.40           3/10      -0.360
     wt2_ppl_sl8192_pp128_s32         3.46           3/10      -0.292
     wt2_jsd_pp512_s32                4.36           1/10      -0.173
     wt2_jsd_pp128_s32 (CURRENT)      5.59           2/10      -0.049
     c4_ppl_sl8192_pp128_s32          6.12           0/10      -0.049
     --- references ---
     arch0 as actually deployed       3.36           2/10   (bench-calib promoted)
     random of the 5                  5.03
     oracle                           0.00
   The CURRENT objective is worse than picking at random (5.59 vs 5.03): among
   archs already tied on wikitext2 JSD, the residual JSD ordering is
   anti-informative for RULER. Note this also CORRECTS the earlier read that
   bench-calib is worthless — by hit-rate it is chance-level (2/10), but by
   REGRET it beats pure loss ranking (3.36 vs 5.59); it avoids the worst picks.
   Swapping the ranking signal to gov_jsd_pp128_s32 is >= current in 9/10
   budgets, strictly better in 5/10, worse in 1 (by 0.60 pts, inside noise).
   Mean regret 5.59 -> 2.82; after subtracting the 1.34-pt max-of-5 winner's
   curse, REAL regret 4.25 -> 1.48 = 65% reduction. Paired sign test p=0.219
   on 6 non-ties — directional, not conclusive at n=10 budgets.
   Rank-ensembling the top-2/top-3 proxies did NOT beat the single best here
   (2.82 / 3.46): with only 5 candidates there is nothing for an ensemble to
   average away.

8. RULER and LongBench-E genuinely CONFLICT inside a band (in-box tau between
   them is only +0.43/+0.47, and the KV-heavy shift that gains +9.4 RULER pts
   costs -2.8 LBE pts on Llama). A single consensus ranker is worse than either
   specialist on its own target (LBE regret 0.96 vs 0.50 for plain loss). Pick
   per target, or benchmark the union of both rankers' top picks.
"""
import os, re, sys, csv, json, glob, argparse
import numpy as np
from scipy import stats

import types
if 'torch' not in sys.modules:                 # correlation.py imports torch
    _t = types.ModuleType('torch'); _t.Tensor = object
    _t.cuda = types.SimpleNamespace(is_available=lambda: False)
    sys.modules['torch'] = _t
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)

DEFAULT_DIR = ('save/correlation/2607301912_Llama-3.1-8B-Instruct_awq_kivi_think_'
               'w234k234v234_g128r128_sk8_t16384_n200_s0_qs_metric_w01599_'
               'metric_eff_kv01599_r')
# the loss the current SECOND_EXPR archive stores (dir tag _st32_pp128)
CUR_LOSS = 'wt2_jsd_pp128_s32'


def load(dirpath, merge_results=False):
    rows = list(csv.DictReader(open(os.path.join(dirpath, 'correlation.csv'))))
    cols = list(rows[0])
    def vec(c):
        return np.array([float(r[c]) if r[c] not in ('', 'nan') else np.nan
                         for r in rows])
    rcols = [c for c in cols if c.startswith('ruler__') and c != 'ruler__avg']
    R = np.clip(np.column_stack([vec(c) for c in rcols]), 0, 1).mean(1)
    L = vec('longbench_e__avg')
    mem = vec('memory')
    pnames = [c for c in cols[16:]
              if not c.startswith(('ruler__', 'longbench_e__', 'longbench__'))]
    P = np.column_stack([vec(c) for c in pnames])
    archs = None
    apath = os.path.join(dirpath, 'archs.csv')
    if os.path.exists(apath):
        archs = [json.loads(r['arch_json'])
                 for r in csv.DictReader(open(apath))]
    # the ZERO-COST structural columns (finding 15/16): get_net_info computes
    # every one of these inside select_joint, so they are free rankers.
    S = {c: vec(c) for c in STRUCT_COLS if c in cols}
    d = dict(P=P, pnames=pnames, R=R, L=L, mem=mem, archs=archs, S=S)
    if merge_results:
        _merge_result_jsons(d, dirpath, len(rows))
    return d


def _merge_result_jsons(d, dirpath, n):
    """Overlay metrics that live in result_<idx>.json but NOT in correlation.csv.

    correlation.csv is only rewritten by `--mode aggregate`, so between a
    measurement sweep and the next aggregate the csv is stale — on this pool it
    was missing 10 metrics before the 2026-09-09 sweep added 9 more. Reading the
    per-idx files directly makes a fresh sweep analysable immediately. Columns
    already in the csv are NOT touched (the csv stays authoritative for them);
    a metric is added only when EVERY idx has a finite value for it, so no rule
    ever sees a half-measured column."""
    md = dirpath
    if not glob.glob(os.path.join(md, 'result_*.json')):
        sub = sorted(glob.glob(os.path.join(dirpath, 'm_*')))
        if sub:
            md = sub[0]
    have = set(d['pnames'])
    vals = {}
    for i in range(n):
        f = os.path.join(md, f'result_{i}.json')
        if not os.path.exists(f):
            return                                  # sweep incomplete — bail
        r = json.load(open(f))
        for k, v in r.items():
            if k in have or k.startswith('_') or not isinstance(v, (int, float)):
                continue
            if k in ('idx',):
                continue
            vals.setdefault(k, {})[i] = float(v)
    add = sorted(k for k, m in vals.items()
                 if len(m) == n and all(np.isfinite(x) for x in m.values()))
    if not add:
        return
    d['pnames'] = d['pnames'] + add
    d['P'] = np.column_stack(
        [d['P']] + [np.array([vals[k][i] for i in range(n)]) for k in add])
    print(f'[merge] +{len(add)} metric(s) from result_*.json not yet in '
          f'correlation.csv: {", ".join(add)}')


STRUCT_COLS = ('wbits', 'kvbits', 'kbits', 'vbits', 'kvdim', 'kdim', 'vdim',
               'eff_kvbits', 'eff_kbits', 'eff_vbits')


def _z(a):
    a = np.asarray(a, float); sd = a.std()
    return (a - a.mean()) / (sd if sd > 1e-12 else 1.0)


def angle_table(d, wins, tgt='R'):
    """Finding 16's decomposition. At FIXED memory an arch has essentially ONE
    degree of freedom — where the budget goes — so project every signal, per
    box, onto the standardised (z_wbits, z_eff_kvbits) plane and read off

        angle   0 deg = pure weights, 90 deg = pure KV  (sign-normalised so a
                lower-is-better proxy points the same way as the target)
        strR2   fraction of the signal's in-box variance the plane explains;
                1 - strR2 is text-sample noise orthogonal to the structure.

    Returns (target_angle, rows) with rows = (name, angle, |dangle|, strR2,
    regret, regret_after_loss_top5), sorted by regret."""
    y = d[tgt]; scale = 100.0 if tgt == 'R' else 1.0
    W, K = d['S'].get('wbits'), d['S'].get('eff_kvbits')
    if W is None or K is None:
        raise SystemExit('angle_table needs wbits + eff_kvbits in correlation.csv')

    def direction(v):
        A, R2 = [], []
        for w in wins:
            X = np.column_stack([_z(W[w]), _z(K[w])]); yy = _z(v[w])
            if not np.isfinite(yy).all():
                return None, np.nan
            c, *_ = np.linalg.lstsq(X, yy, rcond=None)
            A.append(c)
            R2.append(1 - ((yy - X @ c) ** 2).sum() / max((yy ** 2).sum(), 1e-12))
        return np.array(A).mean(0), float(np.mean(R2))

    aT, _ = direction(y)
    thT = float(np.degrees(np.arctan2(aT[1], aT[0])))
    uT = aT / np.linalg.norm(aT)
    li = d['pnames'].index(CUR_LOSS)

    def regret(v, hi, short_k=None):
        rr = []
        for w in wins:
            ww = w if short_k is None else w[np.argsort(d['P'][w, li])[:short_k]]
            rr.append(y[w].max() - y[ww][int(np.argmax(hi * v[ww]))])
        return float(np.mean(rr)) * scale

    rows = []
    cand = ([(n, d['P'][:, i]) for i, n in enumerate(d['pnames'])]
            + [('* ' + n, v) for n, v in d['S'].items()])
    for name, v in cand:
        if not np.isfinite(v).all():
            continue
        a, r2 = direction(v)
        if a is None:
            continue
        u = a / max(np.linalg.norm(a), 1e-9)
        hi = -1 if float(u @ uT) < 0 else 1
        th = float(np.degrees(np.arctan2(hi * a[1], hi * a[0])))
        da = abs(((th - thT + 180) % 360) - 180)
        rows.append((name, th, da, r2, regret(v, hi), regret(v, hi, 5)))
    rows.sort(key=lambda r: r[4])
    return thT, rows


_CONTAM = {}


def _load_contamination_rule():
    """correlation.py::contaminated_pairs WITHOUT importing torch/datasets.

    The rule is read from correlation.py's own source (so there is still ONE
    definition — editing correlation.py changes this) and exec'd against
    utils/metric_specs (stdlib-only) plus the two LongBench dataset lists
    parsed out of utils/longbench.py.
    """
    if 'fn' in _CONTAM:
        return _CONTAM['fn']
    _CONTAM['fn'] = None
    try:
        import ast, re
        from utils.metric_specs import TASKS_BY_NAME
        lb_src = ast.parse(open('utils/longbench.py').read())
        lists = {t.targets[0].id: ast.literal_eval(t.value)
                 for t in lb_src.body if isinstance(t, ast.Assign)
                 and isinstance(t.targets[0], ast.Name)
                 and t.targets[0].id.startswith('LONGBENCH')
                 and isinstance(t.value, ast.List)}
        src = open('correlation.py').read()
        want = ('_metric_corpus', '_bench_col_corpora', 'contaminated_pairs')
        tree = ast.parse(src)
        keep = [n for n in tree.body
                if (isinstance(n, ast.FunctionDef) and n.name in want)
                or (isinstance(n, ast.Assign)
                    and getattr(n.targets[0], 'id', '') == 'DISJOINT_BY_SPLIT')]
        ns = dict(TASKS_BY_NAME=TASKS_BY_NAME, **lists)
        exec(compile(ast.Module(body=keep, type_ignores=[]),
                     'correlation.py', 'exec'), ns)
        _CONTAM['fn'] = ns['contaminated_pairs']
    except Exception as e:
        print(f'  [warn] could not load contamination rule: {type(e).__name__} {e}')
    return _CONTAM['fn']


def clean_mask(pnames, tgt, needle_task='niah_multikey_2'):
    """proxies that do NOT share documents with the target benchmark
    (correlation.py::contaminated_pairs — the SAME rule the campaign reports).
    A contaminated proxy's correlation overstates out-of-sample prediction, so
    a deployed ranker must not be built on one."""
    cp = _load_contamination_rule()
    if cp is None:
        print('  [warn] contamination rule unavailable; no filtering')
        return np.ones(len(pnames), bool)
    contaminated_pairs = cp
    bench = (['ruler__avg'] + [f'ruler__{t}' for t in
             ('niah_single_1', 'niah_single_2', 'niah_single_3',
              'niah_multikey_1', 'niah_multikey_2', 'niah_multikey_3',
              'niah_multivalue', 'niah_multiquery', 'ruler_vt', 'ruler_cwe',
              'ruler_fwe', 'ruler_qa_squad', 'ruler_qa_hotpot')]
             if tgt == 'R' else
             ['longbench_e__avg', 'longbench_e__gov_report',
              'longbench_e__qasper', 'longbench_e__multifieldqa_en',
              'longbench_e__hotpotqa', 'longbench_e__2wikimqa',
              'longbench_e__multi_news', 'longbench_e__trec',
              'longbench_e__triviaqa', 'longbench_e__samsum',
              'longbench_e__passage_count', 'longbench_e__passage_retrieval_en',
              'longbench_e__lcc', 'longbench_e__repobench-p'])
    bad = {m for m, _ in contaminated_pairs(pnames, bench, needle_task)}
    if bad:
        print(f'  [clean] target {tgt}: dropped {len(bad)} contaminated '
              f'proxies: {sorted(bad)[:5]}{" …" if len(bad) > 5 else ""}')
    return np.array([p not in bad for p in pnames])


def windows(mem, m, stride=None):
    o = np.argsort(mem)
    st = stride or max(1, m // 2)
    return [o[i:i + m] for i in range(0, len(o) - m + 1, st)]


def rankz(X):
    """column-wise rank transform to [0,1] — heavy-tailed PPL/JSD safe."""
    return np.apply_along_axis(
        lambda c: stats.rankdata(c) / (len(c) + 1.0), 0, X)


# ── selection rules ──────────────────────────────────────────────────────
# each returns the INDEX (into w) of the arch it picks, given the training
# mask `tr` (all archs outside the window) and the window `w`.

def r_loss(d, w, tr, tgt, li):
    return int(np.argmin(d['P'][w, li]))


def _tau_table(d, tgt):
    """T[i, j] = within-window kendall tau of proxy j vs target in window i.
    Computed once per (m, target); every CV rule reads it."""
    key = ('T', tgt)
    if key not in d['_c']:
        y = d[tgt]
        T = np.zeros((len(d['_wins']), d['P'].shape[1]))
        for i, x in enumerate(d['_wins']):
            for j in range(d['P'].shape[1]):
                t = stats.kendalltau(d['P'][x, j], y[x]).statistic
                T[i, j] = t if np.isfinite(t) else 0.0
        if d.get('_clean', True):
            # a contaminated proxy is never eligible for the panel: force its
            # tau to 0 so argsort can never rank it into the top-k.
            T[:, ~clean_mask(d['pnames'], tgt)] = 0.0
        d['_c'][key] = T
    return d['_c'][key]


def r_best_proxy(d, w, tr, tgt, li):
    """single proxy with the strongest WITHIN-BAND rank corr on training
    windows only (never the scored window, nor any window overlapping it)."""
    key = ('bp', tgt, d['_wi'])
    if key not in d['_c']:
        T = _tau_table(d, tgt)
        ok = np.array([not (set(x) & set(w)) for x in d['_wins']])
        d['_c'][key] = int(np.argmin(T[ok].sum(0)))
    return int(np.argmin(d['P'][w, d['_c'][key]]))


def _fit_ridge(Xtr, ytr, alpha=1.0):
    from sklearn.linear_model import Ridge
    from sklearn.isotonic import IsotonicRegression
    r = Ridge(alpha=alpha).fit(Xtr, ytr)
    p = r.predict(Xtr)
    iso = IsotonicRegression(increasing='auto', out_of_bounds='clip').fit(p, ytr)
    return r, iso


def r_proxy_model(d, w, tr, tgt, li, k=12):
    """ridge on rank-transformed proxies + isotonic calibration, fit on all
    archs outside the window (k best-correlating proxies chosen on train)."""
    key = ('pm', tgt, tuple(sorted(w)), k)
    if key not in d['_c']:
        y = d[tgt]
        sc = np.array([abs(stats.kendalltau(d['P'][tr, j], y[tr]).statistic)
                       for j in range(d['P'].shape[1])])
        sel = np.argsort(-np.nan_to_num(sc))[:k]
        Z = rankz(d['P'][:, sel])
        d['_c'][key] = (sel, _fit_ridge(Z[tr], y[tr]))
    sel, (r, iso) = d['_c'][key]
    Z = rankz(d['P'][:, sel])
    return int(np.argmax(iso.predict(r.predict(Z[w]))))


def r_rank_ens(d, w, tr, tgt, li, k=5):
    """rank-average of the k best-correlating proxies (no fit, no weights)."""
    key = ('re', tgt, tuple(sorted(w)), k)
    if key not in d['_c']:
        y = d[tgt]
        sc = np.array([stats.kendalltau(d['P'][tr, j], y[tr]).statistic
                       for j in range(d['P'].shape[1])])
        sc = np.nan_to_num(sc)
        d['_c'][key] = np.argsort(sc)[:k]      # most NEGATIVE tau = best proxy
    sel = d['_c'][key]
    Z = rankz(d['P'][np.ix_(w, sel)])
    return int(np.argmin(Z.mean(1)))


def r_rank_ens_wb(d, w, tr, tgt, li, k=5):
    """rank-average of the k proxies with the best WITHIN-BAND tau (the
    quantity selection actually faces), chosen on non-overlapping windows."""
    key = ('rw', tgt, d['_wi'], k)
    if key not in d['_c']:
        T = _tau_table(d, tgt)
        ok = np.array([not (set(x) & set(w)) for x in d['_wins']])
        d['_c'][key] = np.argsort(T[ok].sum(0))[:k]
    sel = d['_c'][key]
    Z = rankz(d['P'][np.ix_(w, sel)])
    return int(np.argmin(Z.mean(1)))


def _genome(d, tr):
    """one-hot genome exactly as utils/bench_calib.py builds it."""
    key = ('G',)
    if key not in d['_c']:
        from utils.bench_calib import _collect_vocab, _onehot
        voc = _collect_vocab(d['archs'])
        d['_c'][key] = np.stack([_onehot(a, voc) for a in d['archs']])
    return d['_c'][key]


def _pls_head(X, y, extra=None):
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.linear_model import Ridge
    pls = PLSRegression(n_components=8).fit(X, y)
    def tf(Xq, Eq=None):
        L = pls.transform(Xq)
        return L if Eq is None else np.hstack([L, Eq])
    Ltr = tf(X, extra)
    mu, sd = Ltr.mean(0), Ltr.std(0) + 1e-12
    head = Ridge(alpha=1.0).fit((Ltr - mu) / sd, y)
    return lambda Xq, Eq=None: head.predict((tf(Xq, Eq) - mu) / sd)


def r_calib_genome(d, w, tr, tgt, li):
    """utils/bench_calib.py as a full in-box RANKER (not just a tie-break):
    one-hot genome -> PLS-8 -> head, fit on every arch outside the window."""
    key = ('cg', tgt, d['_wi'])
    if key not in d['_c']:
        G = _genome(d, tr)
        d['_c'][key] = _pls_head(G[tr], d[tgt][tr])
    return int(np.argmax(d['_c'][key](_genome(d, tr)[w])))


def r_calib_hybrid(d, w, tr, tgt, li, k=5):
    """genome PLS-8 latents + the k best within-band proxies (rank-z) in ONE
    head — arch effects the proxies miss, proxies the genome misses."""
    key = ('ch', tgt, d['_wi'], k)
    if key not in d['_c']:
        T = _tau_table(d, tgt)
        ok = np.array([not (set(x) & set(w)) for x in d['_wins']])
        sel = np.argsort(T[ok].sum(0))[:k]
        Z = rankz(d['P'][:, sel])
        G = _genome(d, tr)
        d['_c'][key] = (sel, _pls_head(G[tr], d[tgt][tr], Z[tr]))
    sel, f = d['_c'][key]
    Z = rankz(d['P'][:, sel])
    return int(np.argmax(f(_genome(d, tr)[w], Z[w])))


def r_consensus(d, w, tr, tgt, li, k=5):
    """multi-target: rank-average of the best proxies for BOTH benchmarks, so
    one pick serves RULER and LongBench-E instead of trading them off."""
    key = ('cs', d['_wi'], k)
    if key not in d['_c']:
        ok = np.array([not (set(x) & set(w)) for x in d['_wins']])
        sel = set()
        for t in ('R', 'L'):
            sel |= set(np.argsort(_tau_table(d, t)[ok].sum(0))[:k].tolist())
        d['_c'][key] = np.array(sorted(sel))
    Z = rankz(d['P'][np.ix_(w, d['_c'][key])])
    return int(np.argmin(Z.mean(1)))


def r_oracle(d, w, tr, tgt, li):
    return int(np.argmax(d[tgt][w]))


def r_worst(d, w, tr, tgt, li):
    return int(np.argmin(d[tgt][w]))


RULES = {
    'loss (current)':      r_loss,
    'best-proxy (CV)':     r_best_proxy,
    'rank-ens k=5 glob':   r_rank_ens,
    'rank-ens k=5 in-box': r_rank_ens_wb,
    'ridge+iso k=12':      r_proxy_model,
    'calib genome':        r_calib_genome,
    'calib genome+proxy':  r_calib_hybrid,
    'consensus R+L':       r_consensus,
}


def metric_factors(name):
    """Protocol factors of a registry metric, or None for key-token / custom-loader
    names (they are not part of the designed grid)."""
    from utils.metric_specs import METRIC_TASKS, GROUPS
    t = {x[0]: x for x in METRIC_TASKS}.get(name)
    if t is None:
        return None
    _, g, ds, sp = t; G = GROUPS[g]
    if G.get('use_key_token') or sp.get('kind') or ds is None:
        return None
    # the TASK's own dataset, not the group's first one: group 'A' holds wikitext2
    # AND c4, 'LB_ppl_*' narrativeqa AND qmsum, so datasets[0] mislabelled every c4 /
    # qmsum metric (finding 32 — that bug paired wt2-JSD with c4-PPL as a 'loss' pair)
    d = str(ds); chat = d.startswith('chat:'); d = d.replace('chat:', '')
    corpus = {'wikitext2': 'wt2', 'gov_report': 'gov', 'longbench:narrativeqa': 'nqa',
              'longbench:qmsum': 'qmsum', 'c4': 'c4', 'gsm8k': 'gsm8k'}.get(d, d)
    lt = sp.get('last_tokens')
    return dict(corpus=corpus, chat=chat, seqlen=G['seqlen'], n=G['n_sample'],
                window=(lt if lt else 'full'), stride=sp.get('stride') or 0,
                prefill=bool(sp.get('prefill_prompt')),
                kind='ppl' if sp.get('metric') == 'ppl' else sp.get('loss_func', G['loss_func']))


FACTORS = ('corpus', 'chat', 'seqlen', 'n', 'window', 'stride', 'kind')


def factor_effects(pool_dir, n_boot=4000, seed=0, min_pairs=1):
    """Finding 31. Treat the metric registry as a designed experiment and estimate
    what each protocol knob does, identified ONLY from metric pairs that are equal in
    every other knob (one-factor-apart pairs), so unbalanced cells cannot confound it.
    For each (factor, from, to) contrast returns the mean paired change in band and
    front regret with a bootstrap CI over budget boxes / budgets, plus the MECHANISM:
    change in global tau (order across capacity), local tau (order inside a budget)
    and W/KV loading. CI is over budgets, not over metric pairs — a 1-2 pair contrast
    can be 'significant' and still not generalise; always read the pair count."""
    import itertools, csv
    from collections import defaultdict
    from scipy import stats as sst
    import utils.bench_calib as bc
    names, M, y, mem, idx = bc.load_labelled_pool(pool_dir)
    ar = {int(r['idx']): r for r in csv.DictReader(open(os.path.join(pool_dir, 'archs.csv')))}
    W = np.array([float(ar[int(i)]['wbits']) for i in idx])
    K = np.array([float(ar[int(i)]['eff_kvbits']) for i in idx])
    o = np.argsort(mem); B = [o[k:k + 10] for k in range(0, len(o) - 10 + 1, 5)]
    tax = [(_z(K[w]) - _z(W[w])) / np.sqrt(2) for w in B]
    target = float(np.mean([np.corrcoef(t, _z(y[w]))[0, 1] for t, w in zip(tax, B)]))
    ok = [n for j, n in enumerate(names) if np.isfinite(M[:, j]).all() and metric_factors(n)]
    F = {n: metric_factors(n) for n in ok}
    st = {}
    for n in ok:
        m = M[:, names.index(n)]
        st[n] = dict(band=bc._band_units(m, y, mem), front=bc._front_units(m, y, mem),
                     gtau=-sst.kendalltau(m, y).correlation,
                     ltau=-np.mean([sst.kendalltau(m[w], y[w]).correlation for w in B]),
                     load=-np.mean([np.corrcoef(t, _z(m[w]))[0, 1] for t, w in zip(tax, B)]))

    def rank(f, v):
        if f in ('seqlen', 'n', 'stride'): return float(v)
        if f == 'window': return 1e9 if v == 'full' else float(v)
        if f == 'chat': return 1.0 if str(v) == 'True' else 0.0
        if f == 'kind': return {'jsd': 0, 'ppl': 1}.get(v, 2)
        return {'wt2': 0, 'c4': 1, 'gsm8k': 2, 'qmsum': 3, 'gov': 4, 'nqa': 5}.get(v, 9)
    pairs = defaultdict(list)
    for a, b in itertools.combinations(ok, 2):
        diff = [f for f in FACTORS if F[a][f] != F[b][f]]
        if len(diff) != 1:
            continue
        f = diff[0]
        if rank(f, F[a][f]) > rank(f, F[b][f]):
            a, b = b, a
        pairs[(f, str(F[a][f]), str(F[b][f]))].append((a, b))
    rng = np.random.default_rng(seed); rows = []
    for key, pr in pairs.items():
        if len(pr) < min_pairs:
            continue
        rec = {'factor': key[0], 'from': key[1], 'to': key[2], 'pairs': len(pr)}
        for obj in ('band', 'front'):
            v = np.mean([st[b][obj] - st[a][obj] for a, b in pr], axis=0)
            bs = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rec[obj] = (float(v.mean()), float(lo), float(hi))
        for mech in ('gtau', 'ltau', 'load'):
            rec[mech] = float(np.mean([st[b][mech] - st[a][mech] for a, b in pr]))
        rows.append(rec)
    rows.sort(key=lambda r: (FACTORS.index(r['factor']), rank(r['factor'], r['from']), rank(r['factor'], r['to'])))
    return dict(rows=rows, target_loading=target, n_metrics=len(ok), stats=st, factors=F)


def recommend_metric(d, m=10, tgt='R', pool=None, verbose=True):
    """END-TO-END automatic metric choice (findings 26+27). Give it a labelled
    pool; it returns the metric to use as the search objective.

    It picks its OWN selector from how much labelled data you have, because the
    two selectors have very different learning curves (finding 27):
        < ~65 labelled archs : direction-matching (loading closest to target) —
                               a correlation, stable at ~25 archs
        > ~125               : outcome-simulation (lowest measured in-box regret)
                               — an argmin, needs data but assumes nothing
        in between           : outcome-simulation (no modelling assumption)
    Every number reported is nested (leave-one-box-out), so it is what you would
    actually get — never the hindsight best.
    """
    y = d[tgt]; sc = 100.0 if tgt == 'R' else 1.0
    P = d['P']; pn = d['pnames']; W = d['S']['wbits']; K = d['S']['eff_kvbits']
    wins = windows(d['mem'], m)
    cand = pool if pool is not None else [
        j for j in range(P.shape[1]) if np.isfinite(P[:, j]).all()]
    n_arch = len(y)

    def _t(w):
        return (_z(K[w]) - _z(W[w])) / np.sqrt(2)
    LD = {j: np.array([-np.corrcoef(_t(w), _z(P[w, j]))[0, 1] for w in wins])
          for j in cand}
    LR = np.array([np.corrcoef(_t(w), _z(y[w]))[0, 1] for w in wins])
    per = {j: np.array([y[w].max() - y[w][int(np.argmin(P[w, j]))]
                        for w in wins]) * sc for j in cand}

    mode = 'direction' if n_arch < 65 else 'outcome'
    def _pick(inner):
        if mode == 'direction':
            t0 = np.nanmean(LR[inner])
            return min(cand, key=lambda j: abs(np.nanmean(LD[j][inner]) - t0))
        return min(cand, key=lambda j: per[j][inner].mean())

    held, picks = [], []
    for i in range(len(wins)):
        j = _pick([k for k in range(len(wins)) if k != i])
        held.append(per[j][i]); picks.append(pn[j])
    held = np.array(held)
    from collections import Counter
    win = Counter(picks).most_common(1)[0]
    rng = np.random.default_rng(0)
    bs = np.array([held[rng.integers(0, len(held), len(held))].mean()
                   for _ in range(20000)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    if verbose:
        print(f"  pool: {n_arch} archs, {len(wins)} boxes, {len(cand)} candidates")
        print(f"  selector: {mode}-{'matching' if mode=='direction' else 'simulation'} "
              f"(n_arch {'<' if n_arch < 65 else '>='} 65)")
        print(f"  RECOMMENDED: {win[0]}   (chosen in {win[1]}/{len(wins)} folds)")
        print(f"  expected regret {held.mean():.2f} {tgt} pts  95% CI [{lo:.2f},{hi:.2f}]")
        for nm, c in Counter(picks).most_common()[1:3]:
            print(f"    runner-up: {nm} x{c}")
    return win[0], held.mean(), (lo, hi)


def auto_select_metric(d, wins, tgt='R', pool=None, folds=None):
    """AUTOMATIC metric selection (finding 26). Nested, so the reported number is
    what you would actually get — never the hindsight best.

      outer: hold out one budget box
      inner: on the REMAINING boxes, pick the metric with the lowest mean in-box
             regret (that is the only statistic that has never misled us —
             finding 24's scorecard kills every loading-based heuristic)
      score: that metric's regret on the held-out box

    `pool` restricts the candidate set (e.g. search-legal names only).
    `folds` subsamples the inner boxes, to measure how many LABELLED archs the
    selection actually needs.
    """
    y = d[tgt]; sc = 100.0 if tgt == 'R' else 1.0
    P = d['P']
    cand = pool if pool is not None else [
        j for j in range(P.shape[1]) if np.isfinite(P[:, j]).all()]
    per = {j: np.array([y[w].max() - y[w][int(np.argmin(P[w, j]))] for w in wins])
           for j in cand}
    out, picked = [], []
    rng = np.random.default_rng(0)
    for i in range(len(wins)):
        inner = [k for k in range(len(wins)) if k != i]
        if folds is not None and folds < len(inner):
            inner = list(rng.choice(inner, folds, replace=False))
        j = min(cand, key=lambda j: per[j][inner].mean())
        out.append(per[j][i]); picked.append(d['pnames'][j])
    return np.array(out) * sc, picked


def topk(d, w, tr, tgt, li, fn, k):
    """rule proposes k candidates, all k are BENCHMARKED, best kept — the
    only family that can reach the oracle. Regret = best of the k."""
    if fn is r_loss:
        ord_ = np.argsort(d['P'][w, li])
    else:                                   # re-rank by the rule's own score
        ord_ = _rule_order(d, w, tr, tgt, li, fn)
    return ord_[:k]


def _rule_order(d, w, tr, tgt, li, fn):
    """full in-box ordering of a rule: repeatedly drop its pick."""
    rest = list(range(len(w))); out = []
    while rest:
        sub = np.array([w[i] for i in rest])
        d_sub = dict(d); d_sub['_wins'] = d['_wins']; d_sub['_c'] = d['_c']
        p = fn(d_sub, sub, tr, tgt, li)
        out.append(rest.pop(p))
    return np.array(out)


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def token_variants(pool_dir, tok_metric, twin=None, n_splits=40, seed=0):
    """finding 37: metric VARIANTS computed offline from token_stats/<tok_metric>/<idx>.npz,
    scored like any proxy (band / front regret, in-box tau vs RULER). Also: a held-out
    guard (best variant chosen on half the archs, scored on the other half, minus JSD),
    per-document split-half reliability, and per-document in-box tau."""
    import collections
    from scipy.stats import spearmanr
    from utils.bench_calib import load_labelled_pool, _front_regret, _band_regret
    names, M, y, mem, idx = load_labelled_pool(pool_dir)
    md = pool_dir if glob.glob(os.path.join(pool_dir, 'result_*.json')) else \
        sorted(glob.glob(os.path.join(pool_dir, 'm_*')))[0]
    D = {k: np.load(f) for k, i in enumerate(idx)
         for f in [os.path.join(md, 'token_stats', tok_metric, f'{i}.npz')] if os.path.exists(f)}
    keep = np.array(sorted(D))
    out = dict(n_archs=len(keep), n_total=len(idx))
    if len(keep) < 60:
        return out
    y, mem = y[keep], mem[keep]
    F = list(D[keep[0]]['fields'])
    col = lambda a, n: a['stats'][:, F.index(n)].astype(np.float64)
    stride = int(re.search(r'_s(\d+)', tok_metric).group(1))
    pm0 = col(D[keep[0]], 'p_margin')                 # teacher columns are arch-independent
    cuts = {q: float(np.quantile(pm0, q)) for q in (0.1, 0.25, 0.5)}
    # copy structure of the same scored window (finding 38): save/token_ref/<model>_<group>.npz,
    # written by correlation.py the first time a job builds the group. Joined by (doc, pos),
    # which is how both walk the loader.
    ref = None
    try:
        from utils.metric_specs import TASKS_BY_NAME
        _g = TASKS_BY_NAME[tok_metric][1]
        _model = [t for t in os.path.basename(os.path.normpath(pool_dir)).split('_')
                  if 'Instruct' in t or 'B-' in t]
        _model = os.path.basename(os.path.normpath(pool_dir)).split('_')[1]
        _p = os.path.join(_REPO_ROOT, 'save', 'token_ref', f'{_model}_{_g}.npz')
        if os.path.exists(_p):
            z = np.load(_p)
            pre = sorted({k.split('|')[0] for k in z.files})[0]
            ref = {k.split('|')[1]: z[k] for k in z.files if k.startswith(pre + '|')}
            a0 = D[keep[0]]
            if len(ref['doc']) != len(a0['doc']) or not (ref['pos'] == a0['pos']).all():
                out['token_ref'] = f'MISMATCH {_p} ({len(ref["doc"])} vs {len(a0["doc"])} rows)'
                ref = None
            else:
                out['token_ref'] = (f"{_p}: copy {ref['is_copy'].mean() * 100:.0f}%, "
                                   f"median distance {int(np.median(ref['dist'][ref['is_copy'] == 1]))}")
    except Exception as e:                                       # noqa: BLE001
        out['token_ref'] = f'unavailable ({e!r})'

    def variants(a):
        j, pm, qm, fl = col(a, 'jsd'), col(a, 'p_margin'), col(a, 'q_margin_on_p'), col(a, 'flip')
        doc, pos, ent = a['doc'], a['pos'], col(a, 'p_entropy')
        per_doc = [j[doc == d].mean() for d in np.unique(doc)]
        v = {'JSD (twin)': j.mean(), 'KL(teacher||student)': col(a, 'kl_pq').mean(),
             'CE student (same tokens)': col(a, 'ce_q').mean(), 'top-5 TV': col(a, 'tv_top5').mean(),
             'flip rate': fl.mean(), 'soft flip T=0.5': (1 / (1 + np.exp(qm / 0.5))).mean(),
             'soft flip T=1': (1 / (1 + np.exp(qm))).mean(),
             'margin loss relu(p_m-q_m)': np.maximum(pm - qm, 0).mean(),
             '|margin distortion|': np.abs(pm - qm).mean(),
             'JSD median': np.median(j), 'JSD log-mean': np.log(j + 1e-6).mean(),
             'CE median': float(np.median(col(a, 'ce_q'))),
             'CE log-mean': np.log(col(a, 'ce_q') + 1e-6).mean(),
             'CE trimmed top 1%': np.sort(col(a, 'ce_q'))[:int(len(j) * .99)].mean(),
             'CE excess over teacher': (col(a, 'ce_q') - col(a, 'ce_p')).mean(),
             'KL log-mean': np.log(col(a, 'kl_pq') + 1e-6).mean(),
             'top-5 TV log-mean': np.log(col(a, 'tv_top5') + 1e-6).mean(),
             'JSD trimmed top 1%': np.sort(j)[:int(len(j) * .99)].mean(),
             'JSD entropy-weighted': (j * ent).sum() / ent.sum(),
             'JSD first chunk': j[pos < stride].mean(),
             'JSD after first chunk': j[pos >= stride].mean() if (pos >= stride).any() else np.nan,
             'JSD chunk-start half': j[(pos % stride) < stride / 2].mean(),
             'JSD chunk-end half': j[(pos % stride) >= stride / 2].mean(),
             'JSD per-doc max': max(per_doc), 'JSD per-doc median': float(np.median(per_doc))}
        if ref is not None:
            cp, dd = ref['is_copy'] == 1, ref['dist']
            ml = np.maximum(pm - qm, 0)
            for nm, sel in [('copied tokens', cp), ('first-occurrence tokens', ~cp),
                            ('copies from >512 back', cp & (dd > 512)),
                            ('copies from >2048 back', cp & (dd > 2048)),
                            ('copies from inside the window', cp & (ref['in_answer'] == 1))]:
                if sel.sum() >= 50:
                    v[f'JSD on {nm}'] = j[sel].mean()
                    v[f'margin loss on {nm}'] = ml[sel].mean()
                    v[f'CE on {nm}'] = col(a, 'ce_q')[sel].mean()
        for q, tau in cuts.items():
            fk, cf = pm < tau, pm > np.quantile(pm0, 1 - q)
            v[f'JSD on forks (margin<q{int(q*100)})'] = j[fk].mean()
            v[f'flip on forks (margin<q{int(q*100)})'] = fl[fk].mean()
            v[f'margin loss on forks (margin<q{int(q*100)})'] = np.maximum(pm - qm, 0)[fk].mean()
            v[f'JSD on confident (margin>q{int((1-q)*100)})'] = j[cf].mean()
        return v

    rows = [variants(D[k]) for k in keep]
    keys = list(rows[0])
    X = np.array([[r[n] for n in keys] for r in rows])
    if twin is not None and twin in names:
        out['twin_max_abs_diff'] = float(np.nanmax(np.abs(X[:, 0] - M[keep, names.index(twin)])))
    o = np.argsort(mem)
    boxes = [o[s:s + 10] for s in range(0, len(o) - 9, 5)]
    both = lambda v, I=None: ((_band_regret(v, y, mem) + _front_regret(v, y, mem)) / 2 if I is None
                              else (_band_regret(v[I], y[I], mem[I]) + _front_regret(v[I], y[I], mem[I])) / 2)
    ok = [c for c in range(len(keys)) if np.isfinite(X[:, c]).all()]
    out['rows'] = sorted([dict(name=keys[c], band=_band_regret(X[:, c], y, mem),
                               front=_front_regret(X[:, c], y, mem),
                               tau=float(np.nanmean([spearmanr(X[w, c], -y[w])[0] for w in boxes])))
                          for c in ok], key=lambda r: r['band'] + r['front'])
    rng = np.random.default_rng(seed); g, picks = [], []
    for _ in range(n_splits):
        A, B = [], []
        for k in range(0, len(o) - 1, 2):
            p = o[k:k + 2].copy(); rng.shuffle(p); A.append(p[0]); B.append(p[-1])
        A, B = np.array(A), np.array(B)
        best = min(ok, key=lambda c: both(X[:, c], A))
        picks.append(keys[best]); g.append(both(X[:, best], B) - both(X[:, 0], B))
    out['held_out'] = (float(np.mean(g)), float(np.std(g) / np.sqrt(n_splits)),
                       collections.Counter(picks).most_common(4))
    jd = np.array([[D[k]['stats'][D[k]['doc'] == d, F.index('jsd')].mean()
                    for d in np.unique(D[k]['doc'])] for k in keep])
    nd = jd.shape[1]
    r = np.nanmean([spearmanr(jd[w, :nd // 2].mean(1), jd[w, nd // 2:].mean(1))[0] for w in boxes])
    out['doc_split_half'] = (nd, float(r), float(2 * r / (1 + r)))
    out['doc_tau'] = [float(np.nanmean([spearmanr(jd[w, d], -y[w])[0] for w in boxes])) for d in range(nd)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=DEFAULT_DIR)
    ap.add_argument('--m', type=int, nargs='+', default=[6, 10, 20])
    ap.add_argument('--loss_col', default=CUR_LOSS)
    ap.add_argument('--factors', action='store_true',
                    help='finding 31: per-knob effects from one-factor-apart metric pairs, then exit')
    ap.add_argument('--merge_results', action='store_true',
                    help='also read metrics present in result_<idx>.json but '
                         'missing from correlation.csv (stale between '
                         '`--mode aggregate` passes)')
    ap.add_argument('--angles', action='store_true',
                    help="finding 16: print every signal's in-box direction on "
                         'the (wbits, eff_kvbits) plane and exit')
    ap.add_argument('--token_variants', nargs='+', metavar=('TOK_METRIC', 'TWIN'),
                    help='finding 37: score offline variants from --dir token_stats/<TOK_METRIC>, '
                         'optionally checking the JSD column against metric TWIN, then exit')
    ap.add_argument('--no_clean', action='store_true',
                    help='keep corpus-contaminated proxies in the panel '
                         '(measures what the contamination is worth)')
    a = ap.parse_args()

    if a.token_variants:
        tv = token_variants(a.dir, a.token_variants[0], *a.token_variants[1:2])
        print(f"{a.token_variants[0]}: {tv['n_archs']}/{tv['n_total']} archs with token stats")
        if 'rows' not in tv:
            return
        if 'twin_max_abs_diff' in tv:
            print(f"  check vs {a.token_variants[1]}: max |JSD(tok) - twin| = {tv['twin_max_abs_diff']:.2e}")
        base = tv['rows'][[r['name'] for r in tv['rows']].index('JSD (twin)')]
        b0 = (base['band'] + base['front']) / 2
        print(f"  {'variant':42s} {'band':>5} {'front':>6} {'mean':>6} {'locT':>6} {'vs JSD':>7}")
        for r in tv['rows']:
            mm = (r['band'] + r['front']) / 2
            print(f"  {r['name']:42s} {r['band']:5.2f} {r['front']:6.2f} {mm:6.2f} {r['tau']:6.3f} {mm - b0:+7.2f}")
        g, se, picks = tv['held_out']
        print(f"  held-out (best variant picked on half the archs) minus JSD: {g:+.2f} +- {se:.2f}; picks {picks}")
        if 'token_ref' in tv:
            print(f"  copy structure: {tv['token_ref']}")
        nd, rr, rel = tv['doc_split_half']
        dt = np.array(tv['doc_tau'])
        print(f"  documents: split-half in-box rho {rr:.3f} -> reliability of all {nd}: {rel:.3f}; "
              f"per-doc in-box tau min {dt.min():.2f} median {np.median(dt):.2f} max {dt.max():.2f}")
        return

    if a.factors:
        fx = factor_effects(a.dir)
        print(f"{fx['n_metrics']} metrics, RULER loading target {fx['target_loading']:+.2f}. "
              f"Delta = to - from; regret negative = better; * = 95% CI excludes 0 (over budgets).")
        print(f"  {'factor':7s} {'from -> to':18s} {'pairs':>5} {'d_band':>8} {'d_front':>8} "
              f"{'d_globT':>8} {'d_locT':>7} {'d_load':>7}")
        for r in fx['rows']:
            sb = '*' if (r['band'][1] > 0 or r['band'][2] < 0) else ' '
            sf = '*' if (r['front'][1] > 0 or r['front'][2] < 0) else ' '
            print(f"  {r['factor']:7s} {r['from']+' -> '+r['to']:18s} {r['pairs']:5d} "
                  f"{r['band'][0]:+7.2f}{sb} {r['front'][0]:+7.2f}{sf} {r['gtau']:+8.2f} "
                  f"{r['ltau']:+7.2f} {r['load']:+7.2f}")
        return
    d = load(a.dir, merge_results=a.merge_results)
    d['_clean'] = not a.no_clean
    li = d['pnames'].index(a.loss_col)
    print(f"pool: {len(d['R'])} archs   memory "
          f"{d['mem'].min()/1e9:.2f}-{d['mem'].max()/1e9:.2f} GB   "
          f"{d['P'].shape[1]} proxies   selection loss = {a.loss_col}\n")

    if a.angles:
        for m in a.m:
            wins = windows(d['mem'], m)
            for tgt, unit in (('R', 'RULER'), ('L', 'LBE')):
                thT, rows = angle_table(d, wins, tgt)
                print(f"===== box {m} ({len(wins)} boxes)  target {tgt}  "
                      f"in-box direction {thT:+.0f} deg "
                      f"(0 = pure wbits, 90 = pure eff_kvbits) =====")
                print(f"  {'signal':38s} {'angle':>6} {'|d|':>4} {'strR2':>6} "
                      f"{'regret':>7} {'loss-top5':>9}")
                for nm, th, da, r2, rg, rg5 in rows:
                    print(f"  {nm:38s} {th:6.0f} {da:4.0f} {r2:6.3f} "
                          f"{rg:7.2f} {rg5:9.2f}")
                c = np.array([r[2] for r in rows]); g = np.array([r[4] for r in rows])
                print(f"  corr(|d angle|, regret) = {np.corrcoef(c, g)[0, 1]:+.3f}"
                      f"   over {len(rows)} signals\n")
        return

    for m in a.m:
        wins = windows(d['mem'], m)
        d['_wins'] = wins; d['_c'] = {}
        print(f"===== budget box = {m} near-iso-memory archs "
              f"({len(wins)} boxes) =====")
        for tgt, unit, scale in (('R', 'RULER pts', 100.0),
                                 ('L', 'LBE pts', 1.0)):
            y = d[tgt]
            span = np.mean([y[w].max() - y[w].min() for w in wins]) * scale
            print(f"  --- target {tgt}  (mean in-box spread "
                  f"{span:.2f} {unit}) ---")
            base = None
            for name, fn in list(RULES.items()) + [('ORACLE', r_oracle),
                                                   ('worst', r_worst)]:
                reg, hit = [], 0
                for wi, w in enumerate(wins):
                    d['_wi'] = wi
                    tr = np.setdiff1d(np.arange(len(y)), w)
                    p = fn(d, w, tr, tgt, li)
                    reg.append(y[w].max() - y[w][p])
                    hit += int(y[w][p] == y[w].max())
                reg = np.array(reg) * scale
                if base is None and name.startswith('loss'):
                    base = reg.mean()
                delta = ('' if base is None or name.startswith('loss')
                         else f'   {(base-reg.mean())/base*100:+5.1f}% vs loss')
                print(f"    {name:20s} regret mean {reg.mean():6.2f}  "
                      f"med {np.median(reg):6.2f}  p90 {np.percentile(reg,90):6.2f}"
                      f"  top1 {hit}/{len(wins)}{delta}")
            for kv in (2, 3):
                for nm, fn in (('loss', r_loss), ('rank-ens in-box',
                                                  r_rank_ens_wb)):
                    reg = []
                    for wi, w in enumerate(wins):
                        d['_wi'] = wi
                        tr = np.setdiff1d(np.arange(len(y)), w)
                        cand = topk(d, w, tr, tgt, li, fn, kv)
                        reg.append(y[w].max() - y[w][cand].max())
                    reg = np.array(reg) * scale
                    print(f"    +verify top{kv} {nm:12s} regret mean "
                          f"{reg.mean():6.2f}  med {np.median(reg):6.2f}  "
                          f"p90 {np.percentile(reg,90):6.2f}"
                          f"   {(base-reg.mean())/base*100:+5.1f}% vs loss")
        # ── the DEPLOYABLE recipe: the box holds 41-970 archs but only the
        # loss-shortlisted K can afford a proxy measurement. How big must K be?
        print(f"  --- shortlist study (box {m}: rank by archive loss, measure "
              f"the proxy panel on the top-K only, then re-rank) ---")
        for tgt, scale, unit in (('R', 100.0, 'RULER pts'), ('L', 1.0, 'LBE pts')):
            y = d[tgt]
            line = []
            for K in (1, 2, 3, 5, 8, m):
                reg = []
                for wi, w in enumerate(wins):
                    d['_wi'] = wi
                    tr = np.setdiff1d(np.arange(len(y)), w)
                    short = w[np.argsort(d['P'][w, li])[:K]]
                    p_ = r_rank_ens_wb(d, short, tr, tgt, li)
                    reg.append(y[w].max() - y[short][p_])
                line.append(f'K={K:<3d} {np.mean(reg)*scale:5.2f}')
            print(f"    {tgt} ({unit}): " + '   '.join(line))
        print()


if __name__ == '__main__':
    main()

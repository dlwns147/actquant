"""ruler_failure_analysis.py — WHAT does a RULER failure actually look like
under KV/weight quantization, on Llama-3.1-8B and Qwen2.5-7B?

Context
-------
correlation.py dumps every RULER generation (utils/ruler.py ->
`per_example_s<seed>.jsonl`: task, sample_index, prediction, references,
per-example score, token counts, and per generated token the top-K candidates
with the top1-top2 `margin`). The aggregate scores say an arch loses N points;
these dumps say HOW.

Scoring is case-insensitive SUBSTRING containment (utils/ruler_utils/
common_utils.py): `string_match_all` = fraction of references found (every task
except the two QA ones), `string_match_part` = 1.0 if ANY alias is found
(ruler_qa_squad / ruler_qa_hotpot). So a failure is always "the reference
string is not in the generated text", and the interesting question is why.

Taxonomy (applied to every row with score < 1.0, in this order)
    format-miss   reference IS present after whitespace/punct normalisation but
                  the scorer said 0 -> a SCORING artifact, not a model failure
    empty         nothing generated (or only whitespace/punctuation)
    refusal       explicit "not mentioned / cannot find / there is no ..."
    repetition    degenerate loop (a 4-gram covers >=50% of the generation)
    truncated     hit the task's generation cap with no reference found
    partial       0 < score < 1 (multi-reference tasks only: found some)
    wrong         coherent, in-budget, confidently or not — just not the answer
`wrong` is then split by the mean top1-top2 margin over the generated tokens
into `wrong-confident` (>= median of CORRECT rows) and `wrong-uncertain`.

Run:
  python3 tests/ruler_failure_analysis.py --model qwen      # 16384
  python3 tests/ruler_failure_analysis.py --model llama     # 32768 + 65536
  python3 tests/ruler_failure_analysis.py --model both --examples 3

Findings (200 archs x 650 generations per cell; Qwen2.5-7B @16384,
Llama-3.1-8B @32768 and @65536 — the lengths each campaign actually dumped)
--------------------------------------------------------------------------
NOTE the length confound: no Llama dump exists at 16384, so Llama-vs-Qwen
differences below mix MODEL with CONTEXT LENGTH. Llama@32768 vs @65536 is the
clean length contrast; treat cross-model numbers as directional.

A. There are TWO failure regimes, separated by the model's own confidence.
   Splitting archs into quality quartiles and looking at the `wrong` rows'
   mean top1-top2 margin (nats, vs the median margin on CORRECT rows):
                        Qwen@16K        Llama@32K       Llama@64K
     worst 25%      1.2% conf-wrong   4.4%            4.9%
     best  25%     53.7%             46.7%           44.5%
   Heavily quantized archs are wrong AND uncertain — the KV cache is degraded
   and the model knows. Lightly quantized archs are wrong but as confident as
   when they are right: that is residual task difficulty, not quantization
   damage. Both models agree. Useful consequence: mean generation margin is an
   unsupervised, label-free damage signal.

B. The dominant failure of a BADLY quantized arch is not a wrong answer, it is
   FAILURE TO TERMINATE. Share of ALL generations in the worst quartile:
                     truncated   repetition   sum
     Qwen@16K          29.5%        2.4%     31.9%
     Llama@32K         42.8%       31.9%     74.7%
     Llama@65536       46.5%       32.9%     79.4%
   Llama collapses into generation loops; Qwen does not. Llama also produces
   failure modes Qwen essentially never shows: 15.3% of niah_multikey_2 rows
   at 32768 are EMPTY (1-3 whitespace tokens then eos), and 20.7% of
   niah_multikey_3 rows at 65536 are explicit REFUSALS ("not mentioned"),
   vs 0.7% for Qwen. This is consistent with tests/test_sink_per_layer.py's
   cross-model result that attention-sink recovers more on Llama (49%) than on
   Qwen (26%) — Llama's failure is the one a sink/rotation primitive fixes.

C. On NIAH the model often FINDS the needle and fails to COPY it. Scoring is
   substring containment, so one wrong hex digit in a 36-char uuid scores 0,
   identically to emitting nothing. Measuring the closest uuid-like span in the
   generation against the reference, on rows that scored 0:
                      emits uuid   mean LCP   norm. edit distance
     Qwen  best 25%      100.0%      10.9          0.440
     Qwen  worst 25%      96.5%       6.9          0.839
     Llama best 25%      100.0%      10.4          0.527
     Llama worst 25%      50.8%       1.7          2.299
   (norm.edit > 1 = the closest candidate is much LONGER than the reference,
   i.e. rambling.) Well-quantized archs of BOTH models land ~55% of the
   characters and frequently get the whole first half right; the failure is
   transcription fidelity. Badly quantized Llama does not emit a uuid at all.
   => the binary RULER score hides a graded signal. A prefix/edit-distance
   RULER variant would be far less noisy at identical GPU cost, which matters
   directly for tests/bench_selection_regret.py's in-box ranking problem.

D. Per-task, the failure TYPE is structural, not incidental:
   * multi-reference tasks (ruler_cwe, ruler_vt, ruler_fwe, niah_multivalue,
     niah_multiquery) fail as `partial` — 40-72% of their rows. They emit a
     well-formed list and recall a fraction of it. ruler_cwe is 71.7% partial
     on Qwen.
   * single-answer NIAH fails as `wrong` (mis-copied uuid) or `truncated`.
   * niah_multikey_3 is the worst NIAH task on both models and is where the true
     quantization headroom sits (see tests/bench_selection_regret.py finding 6).
   * `format-miss` is ~0.00-0.12% everywhere: the substring scorer is NOT
     losing points to formatting. The scores are trustworthy.

E. Length hurts through termination, not retrieval (Llama 32768 -> 65536):
   RULER-avg 0.387 -> 0.335, worst-tier truncation 42.8% -> 46.5%, and
   niah_multikey_3 refusals 10.4% -> 20.7%, while the best quartile's copy
   fidelity is essentially unchanged. Longer context degrades the decode loop
   before it degrades retrieval.

F. GRADED SCORER (--graded) — implemented, measured, and it does NOT do what
   finding C predicted. Recording the negative result.
   `graded(ref,pred) = max(0, 1 - min_edit(ref, any substring of pred)/|ref|)`
   via Myers' bit-vector semi-global search (exact; `_selftest()` checks it
   against the O(nm) DP on 400 random pairs and checks that it reduces to the
   binary scorer when the reference occurs verbatim). References shorter than
   --graded_min_len (default 8) stay BINARY: partial credit on a 5-letter
   dictionary word is noise ('piano' is 3 edits from 'plans').

   What it changes — consistently across all three cells:
                        binary   graded    delta
     Qwen  @16384        0.629    0.710   +0.081
     Llama @32768        0.387    0.468   +0.080
     Llama @65536        0.335    0.411   +0.077
   and always through the SAME five tasks (the ones with long references):
   niah_single_3 (+0.26..+0.31), niah_multikey_3 (+0.21..+0.29),
   ruler_qa_squad (+0.20..+0.23), ruler_qa_hotpot (+0.17..+0.19),
   ruler_cwe (+0.09..+0.13). The other eight are byte-identical.
   Per-example, 23.9% of Qwen rows score exactly 0 under the binary scorer and
   the graded one gives 63.6% of those non-zero credit.

   What it does NOT change:
   * NOISE. Split-half reliability (Spearman-Brown, 25 vs 25 samples):
       Qwen  0.9968 -> 0.9964      Llama@32K 0.9985 -> 0.9990
       Llama@64K 0.9981 -> 0.9988
     i.e. a wash. The prediction that grading would cut noise was WRONG: at
     13 tasks x 50 samples the binary score is already reliable to ~0.997, and
     the substring cliff contributes BIAS (a uniform downward shift), not
     variance — and bias cancels in a rank correlation.
   * SELECTION. Arch rankings agree at tau 0.963 (Qwen) / 0.979 / 0.977, and
     on Qwen the rank-ensemble's in-box regret gets slightly WORSE against the
     graded target (0.75 -> 0.94 pts). 31/39 boxes pick the same arch.

   What it modestly does improve: PREDICTABILITY. Mean in-box Kendall tau of
   the leading proxies against the target rises
       Qwen -0.462 -> -0.493,  Llama@32K -0.534 -> -0.542,  @64K -0.528 -> -0.536
   every proxy except the needle_* pair improving. So the graded score is a
   better REGRESSION target (surrogate fitting, sensitivity studies, anywhere
   the bad end needs gradient) but not a better SELECTION target, and it is
   NOT comparable to published RULER numbers — report it beside the binary
   score, never instead of it.
   --graded_min_len 4 shifts the mean to 0.801 on Qwen and drops rank
   agreement to tau 0.917: too aggressive, keep 8.

G. HOW MUCH ACCURACY DOES EACH FAILURE MODE ACTUALLY COST? (points of
   RULER-avg attributable to each category = sum(1 - score) over its rows / N)
                       gap  copy-miss  retr-fail  no-term  refusal  partial
     Qwen  worst 25%  0.604    0.023      0.193    0.236    0.023    0.128
     Qwen  best  25%  0.136    0.025      0.046    0.007    0.001    0.057
     Llama worst 25%  0.966    0.010      0.156    0.765    0.023    0.012
     Llama best  25%  0.237    0.039      0.117    0.007    0.003    0.071
   ('copy-miss' = a `wrong` row whose graded score is >= 0.5, i.e. the needle
   was found and mis-transcribed; 'retr-fail' = a `wrong` row below that.)

   => The dramatic-looking COPY failure of finding C is NOT where the accuracy
      is: 18% (Qwen) / 16% (Llama) of the deployable-tier gap, the SMALLEST
      named bucket there. That is exactly why the graded scorer of finding F
      failed to improve selection — it credits only this bucket, and selection
      operates at the end of the range where the bucket is smallest.
   => NON-TERMINATION is catastrophic but only for archs nobody would deploy:
      79% of Llama's worst-quartile gap, 3% of its best-quartile gap.
   => At the deployable end the loss is genuine RETRIEVAL failure (34-49%) plus
      PARTIAL recall on the multi-reference tasks (30-42%).

   And most of the raw gap is not quantization at all. Against the measured
   FP16-weights + KV4 ceiling, of the best quartile's raw gap-to-1.0 only
     Qwen  0.050 of 0.129 = 39%   Llama 0.082 of 0.189 = 43%
   is reachable headroom; ruler_qa_squad and ruler_vt are already AT or ABOVE
   the ceiling. The reachable part concentrates in niah_multikey_3
   (0.148 Qwen / 0.285 Llama), ruler_cwe and ruler_fwe.
   CAVEATS: the Llama reference was measured @16384 while its scores are
   @32768, so its "quant gap" is length-OPTIMISTIC; and the Qwen reference's
   niah_multivalue cell is 0.00 (anomalous) so that row's verdict is void.

H. "sink, rotation" — sink IS ALREADY ON, and what non-termination is driven by.
   The campaigns run attn_sink=8 (dir tag _sk8; confirmed in the RULER artefact
   meta.json: attn_sink: 8), so every number above is the POST-sink residual.
   The untried lever is KV Hadamard rotation, which is still tests/-only (no
   hit for hadamard/rotate_kv anywhere in evaluator.py / model/ / quant/ /
   utils/ / search.py / post_search.py / correlation.py).
   Is a KV-side lever even the right one? Non-termination rate (truncated +
   repetition + empty) across 200 Qwen archs, mean 11.6%, range 0.2-69.4%:
       GLOBAL tau:   wbits -0.623   kbits -0.322   memory -0.687
       IN-BOX tau:   wbits +0.208   kbits -0.510   eff_kvbits -0.501
                     frac of K layers at 2-bit  +0.517
   Globally it looks like a weight-bit problem; AT FIXED MEMORY it is a
   KV-bit problem, driven by 2-bit K layers — which is exactly the regime
   tests/test_attention_sink.py measured rotation helping (2-bit JSD -22.5%).
   So rotation is the right KIND of lever, but note its RULER rescue was only
   ever measured at UNIFORM 2-bit KIVI, never on a mixed-precision arch.

I. RULER MEASUREMENT NOISE — the earlier "split-half reliability 0.997, so
   RULER is not noisy" reading was the WRONG statistic for selection. That
   number is a whole-pool ranking correlation, and the pool spans 0.03-0.91,
   so it is trivially high. The decision-relevant quantity is the resolution
   of a comparison INSIDE a budget box. Paired bootstrap over the 50 shared
   prompts (all archs see identical prompts — same seed — so comparisons are
   paired; pairing buys 1.22x):
       per-arch SE of the absolute RULER-avg      1.15 pts
       SE of a paired arch-vs-arch difference     1.39 pts
       95% resolution at n=50                     2.72 pts
       in-box best-vs-2nd-best gap                1.56 pts
     => only 23% of budget boxes have a statistically resolvable winner.
   Per-task SE is far worse: ruler_qa_hotpot 6.82, ruler_qa_squad 6.38,
   niah_multikey_2 4.17 pts. Never read a single-task RULER delta at n=50.

   What does NOT fix it:
     * dropping the noisy tasks — resolution gets WORSE, because averaging over
       tasks is itself the variance reduction (all 13: 2.72 pts; drop the 2 QA:
       2.79; drop QA+cwe: 3.04; NIAH-only: 3.54).
     * more samples — brutal scaling: n=200/task = 1.36 pts and 114 min/arch,
       n=800/task = 0.68 pts and 458 min/arch, and even then only 59% of boxes
       become decisive.
     * the graded scorer (finding F) — reliability unchanged.

   What does: DO NOT SELECT ON RULER. A proxy metric is deterministic given
   the arch (SE exactly 0) and gov_ppl_pp512_s128 has in-box tau -0.72 at
   ~2 min/arch vs 28.6 min for one RULER pass. The proxy panel's 0.75-pt
   in-box regret is BELOW the benchmark's own 2.72-pt resolution — a noiseless
   tau=-0.72 ranker beats a noisy direct measurement when the differences to
   resolve (1.56 pts) sit under the measurement's resolution.

   Consolation: the confusion is cheap. Re-measuring a top-k shortlist with a
   fresh 50-prompt draw and keeping the argmax costs only 0.10 (k=2) / 0.15
   (k=3) / 0.18 (k=5) pts of true accuracy versus a noiseless verify, because
   archs that noise cannot separate are genuinely near-equal. So the
   "verify top-3 reaches the oracle" result in
   tests/bench_selection_regret.py finding 7 is optimistic by ~0.15 pts (it
   used the recorded scores as ground truth, i.e. a noiseless verify) — but
   only by that much.

J. WHY IS RULER NOISY? It is BINOMIAL-limited, and the variance IS the signal.
   (Qwen@16384, 200 archs x 13 tasks x 50 prompts = 130,000 scored generations.)

   1. The per-example score is essentially a coin flip: 26.8% of rows score
      exactly 0, 52.1% exactly 1, only 21.1% land in between. So a task score
      is a mean of 50 Bernoulli trials.
   2. Per-task SE sits ON the binomial floor sd/sqrt(50), and the worst tasks
      are exactly the ones sitting at p ~ 0.5 where Bernoulli variance is
      maximal:
        ruler_qa_hotpot  p=0.476  per-example sd 0.483 -> SE 6.84 pts
        ruler_qa_squad   p=0.493  sd 0.451             -> SE 6.38 pts
        niah_single_1    p=0.946  sd 0.113             -> SE 1.59 pts
      Tasks whose scorer returns a FRACTION rather than 0/1 (ruler_cwe only 26%
      binary, ruler_vt 41%, niah_multivalue 47%) have 2-4x lower sd. Averaging
      13 tasks brings RULER-avg SE to ~1.16 pts.
   3. The prompt set is calibrated to the discrimination range — that is WHY it
      is noisy. Fraction of the 650 prompts by "share of the 200 archs that
      solve it": always-wrong 2.6%, mostly-wrong 8.8%, COIN-FLIP (25-75%)
      54.9%, mostly-right 26.2%, always-right 7.5%.
   4. Those coin-flips are NOT junk items — they are the informative ones.
      Per-prompt Spearman of (score across archs) vs (arch RULER-avg):
      mean +0.684 over the coin-flips; 92% exceed +0.5, only 2% fall below
      +0.2. A coin-flip prompt is a THRESHOLD detector, not a random one.
      Example, niah_multikey_3 prompt #1 (solved by 52% of archs):
        best   idx9   RULER .907  correct uuid,           margin 13.72
        p75    idx82  RULER .822  correct uuid,           margin  9.51
        median idx91  RULER .667  a DIFFERENT well-formed uuid (distractor
                                  needle), rambles to the 128 cap, margin 6.12
        worst  idx199 RULER .033  '\[math\]' nonsense,    margin  2.04
      Monotone in arch quality, and the margin decays monotonically with it.
   5. Variance decomposition of the per-example score:
        between-ARCH   (the signal)                23.7%
        between-PROMPT (shared difficulty)         32.5%  <- cancels when paired
        ARCH x PROMPT  (interaction + residual)    43.8%  <- does NOT cancel
      This is why the paired bootstrap of finding I only bought 1.22x: WHICH
      prompts an architecture fails is idiosyncratic to that architecture, so
      handing every arch identical prompts removes only a third of the variance.
   6. Model confidence does NOT explain which prompts are unstable:
      corr(per-prompt score SD across archs, mean top1-top2 margin) = +0.077;
      stable vs unstable prompts have near-identical margins (6.94 vs 7.03) and
      generation lengths (61.4 vs 56.3 tokens). The instability is real
      capability difference between architectures, not model uncertainty.
   7. Dropping the coin-flips BACKFIRES: keeping only the 292 "decisive"
      prompts raises RULER-avg SE 1.16 -> 1.91 pts AND collapses the
      between-arch spread 21.3 -> 14.5 pts. Signal is lost faster than noise.

   => Only two levers exist. (a) More prompts — sqrt(n), so 4x the samples to
      halve the SE (finding I priced this: n=200/task = 114 min/arch).
      (b) FRACTIONAL per-item scoring, the mechanism that makes ruler_cwe 4x
      quieter than ruler_qa_hotpot. Measured effect of the finding-F graded
      scorer on per-example dispersion:
        niah_single_3 -56.4%,  niah_multikey_3 -29.2%,  ruler_qa_squad -29.1%,
        ruler_qa_hotpot -22.0%, ruler_cwe -10.8%,  13-task mean -14.2%
        (per-task SE 5.21 -> 4.47 pts)
      but it compresses the between-arch SIGNAL by a similar factor (in-box
      spread 29.85 -> 24.49 pts), which is exactly why finding F measured
      unchanged split-half reliability and tau 0.96 rank agreement. Grading
      buys precision in the ABSOLUTE number, not in the RANKING.

K. WHAT "NOISE" MEANS HERE (and a correction of finding I's emphasis).
   RULER generation is GREEDY (the yaml sets temperature 0.0) and bit-exact
   reproducible: re-running Qwen idx0 in a different job on a different node
   reproduced all 13 task scores to the last digit (mean 0.8974 both,
   0/13 changed). There is no run-to-run randomness and no GPU nondeterminism
   to speak of.
   The "noise" quantified in findings I and J is ONE thing only: sampling
   variability over WHICH PROMPTS were drawn. n=50 estimates an arch's accuracy
   on the population of RULER prompts of that type from a 50-prompt sample.
   The number is perfectly REPRODUCIBLE and merely IMPRECISE as an estimate of
   that population quantity — two different properties that the word "noise"
   conflates.
   Measured directly by splitting the 50 prompts into two disjoint 25-prompt
   draws (Qwen@16384, 200 archs):
     same arch, draw A vs draw B      mean |diff| 1.65 pts (max 7.12)
     corr(A, B) across the 200 archs  0.9958      <- the RANKING is stable
     top-1 of a 10-arch budget box    disagrees in 21/39 boxes = 54%
     ...but when it disagrees, the two candidates differ by only 0.60 pts on
        the full 50 prompts (max 1.22)
   So finding I's "only 23% of boxes have a resolvable winner" is literally
   true but misleadingly alarming. The accurate statement: the prompt draw
   only ever swaps archs that are genuinely near-equal, and the DECISION cost
   of that ambiguity is ~0.6 pts, not the 2.72-pt resolution figure. Ranking
   archs that are far apart is essentially exact.

L. IS A RULER GAP REAL? — the flip-asymmetry test, and what it says about the
   post_search top-5 table.
   Two archs at the SAME memory see the SAME prompts, so every disagreement is
   architectural or sampling. Count "forward" flips (the higher-scoring arch
   solves a prompt the other fails) against "reverse" flips. Pure sampling
   noise => forward ~= reverse. Qwen@16384, near-iso-memory pairs (<0.5% apart):

      gap (pts)  pairs  forward  reverse  ratio   verdict
        0-1        82     4129     3865    1.07   coin flip
        1-2        67     3508     2847    1.23   coin flip
        2-3        47     2676     1814    1.48   coin flip
        3-5        95     5865     3549    1.65   mostly noise
        5-10      161    13311     5771    2.31   mostly noise
       10-20      126    13239     3148    4.21   real
       20+        130    25740     1995   12.90   unambiguous

   A RULER gap below ~3 pts is a coin flip; above ~10 pts it is a genuine
   capability difference. That threshold was derived here from flip asymmetry
   and independently matches the 2.72-pt 95% resolution computed from the
   paired bootstrap in finding I — two unrelated routes to the same number.

   Applied to the measured post_search top-5 run (10 budgets, Llama@16384):
   within-budget spreads were 4.21 6.32 13.69 11.66 17.17 20.77 11.32 5.98
   1.32 2.66 (median 8.82). Only the two SATURATED high-memory budgets
   (6.02 GB spread 1.32, 6.21 GB spread 2.66) sit in the coin-flip regime;
   the other 8 are real architecture differences.
   => The top-5 table is NOT mostly measurement noise. What is random in it is
   the ORDERING: wikitext2 JSD ranks the five archs at tau -0.022 vs RULER, so
   the winner lands in a uniformly random slot (arch0 x2, arch1 x2, arch2 x1,
   arch3 x3, arch4 x2). That is an UNINFORMATIVE PROXY, not a noisy benchmark.

   Generated-token evidence for the same conclusion — 6 iso-memory pairs with
   ~38-pt gaps, 1605 flipped prompts pooled:
     winner solves 224-294 prompts the loser fails; the loser solves only
     9-14 the winner fails  (~25:1, nothing like the ~1:1 of noise)
     loser's failure mode there: wrong 41.1%, partial 30.5%, truncated 23.6%,
     refusal 3.9%, repetition 0.9%
     mean top1-top2 margin on those same prompts: winner 9.81 vs loser 4.28
     nats — the losing architecture is measurably less certain, on identical
     inputs.

M. CAN MORE RULER SAMPLES FIX IT? Yes for precision, no for the decision.
   (Qwen@16384, subsampling the 50 available prompts per task.)

   1. SE follows 1/sqrt(n) exactly — measured, not assumed:
        n/task     5     10     15     25     50
        measured 3.64p  2.51p  2.08p  1.60p  1.15p
        1/sqrt(n) 3.64p  2.57p  2.10p  1.63p  1.15p
      The prompt pool is not the limit: the niah builders GENERATE
      num_samples (default 500) synthetically and the two QA tasks draw from
      SQuAD-dev / HotpotQA, so n can be raised freely.

   2. But the box WINNER barely stabilises. Two independent n-prompt draws,
      how often they pick the same top-1 among a box's 10 archs:
        n/task        5     10     15     25     (50 = 46%, finding K)
        agreement    34%    45%    48%    51%
      A 5x sample increase bought 17 points of agreement and the curve is
      already flattening well below 100%.

   3. Because the quantity being resolved is tiny. Median best-vs-2nd gap
      inside a 10-arch budget box = 0.90 RULER pts. With per-example
      sd 0.248, SE(n) = 24.8/sqrt(13n):
        n=  50/task  SE 0.97p  P(pick the true better of the top-2)  74%   0.5 h/arch
        n= 200/task  SE 0.49p                                        90%   1.9 h/arch
        n= 800/task  SE 0.24p                                       100%   7.6 h/arch
        n=3200/task  SE 0.12p                                       100%  30.5 h/arch
      i.e. 16x the RULER budget to reliably win a difference worth <1 pt.

   4. And none of it touches the actual failure of the post_search top-5 run.
      That table's randomness is NOT measurement noise (finding L: 8 of 10
      budgets show asymmetric, real capability gaps) — it is wikitext2 JSD
      ranking the five archs at tau -0.022 vs RULER. More RULER samples make
      RULER more precise; they do not make the PROXY informative. Sampling
      only helps if you select ON RULER, at 0.5-7.6 h per candidate.

   => Practical split: keep n=50 for campaign-scale ranking (it is already
      past the point of diminishing returns for that job), and raise n to
      ~200 ONLY for the one or two finally-deployed archs, where the absolute
      number goes in a table and 1.9 h/arch is nothing. Fixing selection is a
      RANKING problem (tests/bench_selection_regret.py), not a sampling one.
"""
import os, sys, re, csv, json, glob, argparse
from collections import defaultdict, Counter

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)

CAMPAIGN = {
    'llama': 'save/correlation/2607301912_Llama-3.1-8B-Instruct_awq_kivi_think_'
             'w234k234v234_g128r128_sk8_t16384_n200_s0_qs_metric_w01599_'
             'metric_eff_kv01599_r',
    'qwen':  'save/correlation/2608120441_Qwen2.5-7B-Instruct_awq_kivi_think_'
             'w234k234v234_g128r128_sk8_t16384_n200_s0_eps0.05_qs_metric_'
             'w01599_metric_eff_kv01599_r',
}
# observed generation caps (utils/ruler_utils/*.yaml max_gen_toks)
CAP = {'niah_single_1': 128, 'niah_single_2': 128, 'niah_single_3': 128,
       'niah_multikey_1': 128, 'niah_multikey_2': 128, 'niah_multikey_3': 128,
       'niah_multivalue': 128, 'niah_multiquery': 128, 'ruler_vt': 30,
       'ruler_cwe': 120, 'ruler_fwe': 50, 'ruler_qa_squad': 32,
       'ruler_qa_hotpot': 32}
PART_TASKS = {'ruler_qa_squad', 'ruler_qa_hotpot'}

_REFUSAL = re.compile(
    r"\b(not mention|isn'?t mention|no mention|cannot find|can'?t find|"
    r"unable to|not (?:provided|specified|stated|present|available|found)|"
    r"there (?:is|are) no|does not (?:contain|appear)|i (?:do not|don'?t) (?:know|see)|"
    r"sorry)\b", re.I)
_NORM = re.compile(r'[^a-z0-9]+')


def norm(s):
    return _NORM.sub(' ', s.lower()).strip()


def repetition_ratio(s):
    """largest share of the text covered by one repeated 4-gram of words."""
    w = s.split()
    if len(w) < 12:
        return 0.0
    g = Counter(tuple(w[i:i + 4]) for i in range(len(w) - 3))
    return g.most_common(1)[0][1] * 4.0 / len(w)


def classify(row):
    pred, refs = row['prediction'], row['references']
    sc, task = float(row['score']), row['task']
    npred = norm(pred)
    hit = [r for r in refs if norm(r) and norm(r) in npred]
    if not pred.strip() or not npred:
        return 'empty'
    # the scorer works on the RAW string; if normalisation recovers the answer
    # (punctuation/spacing only) the point was lost to formatting, not recall
    want = len(refs) if task not in PART_TASKS else 1
    if len(hit) >= want and sc < 1.0:
        return 'format-miss'
    if _REFUSAL.search(pred):
        return 'refusal'
    if repetition_ratio(pred) >= 0.5:
        return 'repetition'
    if 0.0 < sc < 1.0:
        return 'partial'
    if row['generated_tokens'] >= CAP.get(task, 128):
        return 'truncated'
    return 'wrong'


def mean_margin(row):
    tk = row.get('topk') or []
    m = [t.get('margin') for t in tk if t.get('margin') is not None]
    return float(np.mean(m)) if m else np.nan


def scan(campaign, length, keep_examples=0):
    pat = f'{campaign}/**/ruler_*_len{length}_s50/per_example_s0.jsonl'
    files = sorted(glob.glob(pat, recursive=True))
    if not files:
        return None
    per_arch = {}                 # idx -> dict(task -> [ (cls, score, margin) ])
    ok_margin = []
    examples = defaultdict(list)
    for f in files:
        idx = int(re.search(r'ruler_(\d+)_len', f).group(1))
        rows = defaultdict(list)
        for line in open(f):
            r = json.loads(line)
            sc = float(r['score'])
            mg = mean_margin(r)
            if sc >= 1.0:
                cls = 'correct'
                if np.isfinite(mg):
                    ok_margin.append(mg)
            else:
                cls = classify(r)
                if keep_examples and len(examples[cls]) < keep_examples:
                    examples[cls].append(
                        (idx, r['task'], r['prediction'][:220],
                         r['references'][:3], sc, r['generated_tokens']))
            rows[r['task']].append((cls, sc, mg))
        per_arch[idx] = rows
    return dict(per_arch=per_arch, ok_margin=np.array(ok_margin),
                examples=examples, n_files=len(files))


def report(name, res, args):
    pa, okm = res['per_arch'], res['ok_margin']
    med_ok = float(np.nanmedian(okm)) if len(okm) else np.nan
    idxs = sorted(pa)
    ravg = {i: np.mean([s for t in pa[i] for _, s, _ in pa[i][t]]) for i in idxs}
    order = sorted(idxs, key=lambda i: ravg[i])
    q = len(order) // 4
    tiers = [('worst 25%', order[:q]), ('mid 50%', order[q:3 * q]),
             ('best 25%', order[3 * q:])]

    print(f'\n{"="*78}\n{name}   {res["n_files"]} archs x 650 rows '
          f'= {res["n_files"]*650:,} generations')
    print(f'  RULER-avg over archs: {np.mean(list(ravg.values())):.3f}  '
          f'(worst {min(ravg.values()):.3f}, best {max(ravg.values()):.3f})')
    print(f'  median top1-top2 margin on CORRECT rows: {med_ok:.2f} nats')

    # ── failure mix by arch tier ──
    print(f'\n  --- failure mix (% of ALL generations) by arch quality tier ---')
    cats = ['correct', 'wrong', 'partial', 'empty', 'repetition', 'truncated',
            'refusal', 'format-miss']
    print(f'    {"tier":10s} {"RULER":>6s} ' +
          ' '.join(f'{c[:9]:>10s}' for c in cats))
    for tname, tidx in tiers:
        cnt = Counter()
        for i in tidx:
            for t in pa[i]:
                for cls, _, _ in pa[i][t]:
                    cnt[cls] += 1
        tot = sum(cnt.values())
        print(f'    {tname:10s} {np.mean([ravg[i] for i in tidx]):6.3f} ' +
              ' '.join(f'{cnt[c]/tot*100:9.2f}%' for c in cats))

    # ── confident-vs-uncertain split of `wrong` ──
    print(f'\n  --- of the `wrong` rows, how CONFIDENT was the model? ---')
    print(f'    (margin >= {med_ok:.2f} = as confident as when it is correct)')
    for tname, tidx in tiers:
        mg = [m for i in tidx for t in pa[i] for cls, _, m in pa[i][t]
              if cls == 'wrong' and np.isfinite(m)]
        if not mg:
            continue
        mg = np.array(mg)
        print(f'    {tname:10s} n={len(mg):6d}  median margin {np.median(mg):5.2f}'
              f'  confidently-wrong {np.mean(mg >= med_ok)*100:5.1f}%')

    # ── per-task failure mix (all archs) ──
    print(f'\n  --- per-task failure mix (% of that task\'s generations) ---')
    print(f'    {"task":18s} {"score":>6s} ' +
          ' '.join(f'{c[:9]:>10s}' for c in cats[1:]))
    tasks = sorted({t for i in pa for t in pa[i]})
    rows_out = []
    for t in tasks:
        cnt = Counter(); ss = []
        for i in idxs:
            for cls, s, _ in pa[i].get(t, []):
                cnt[cls] += 1; ss.append(s)
        tot = sum(cnt.values())
        rows_out.append((t, np.mean(ss), cnt, tot))
    for t, sm, cnt, tot in sorted(rows_out, key=lambda x: x[1]):
        print(f'    {t:18s} {sm:6.3f} ' +
              ' '.join(f'{cnt[c]/tot*100:9.2f}%' for c in cats[1:]))

    if args.examples:
        print(f'\n  --- sample failures ---')
        for cls, ex in res['examples'].items():
            if cls == 'correct':
                continue
            print(f'    [{cls}]')
            for idx, t, p, r, sc, gt in ex[:args.examples]:
                p = p.replace('\n', ' | ')
                print(f'      idx{idx} {t} score={sc:.2f} gen={gt}')
                print(f'        ref  {r}')
                print(f'        pred {p!r}')


_UUIDISH = re.compile(r'[0-9a-f]{4,}[-0-9a-f]*', re.I)


def _lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _edit(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


NIAH = ('niah_single_1', 'niah_single_2', 'niah_single_3', 'niah_multikey_1',
        'niah_multikey_2', 'niah_multikey_3')


def copy_fidelity(campaign, length, stride=3):
    """On FAILED NIAH rows, how close is the emitted string to the needle?

    RULER scores substring containment, so ONE wrong hex digit in a 36-char
    uuid scores exactly 0 — indistinguishable from emitting nothing. This
    separates 'did not retrieve' from 'retrieved but mis-copied': for the
    uuid-like span in the generation closest to the reference, report the
    longest common prefix and the normalised edit distance.
    `stride` subsamples archs (the full pass is ~1.3 GB per length).
    """
    files = sorted(glob.glob(
        f'{campaign}/**/ruler_*_len{length}_s50/per_example_s0.jsonl',
        recursive=True))
    if not files:
        return
    # rank archs by mean score so the tiers match report()'s
    score = {}
    rowsof = {}
    for f in files:
        idx = int(re.search(r'ruler_(\d+)_len', f).group(1))
        rowsof[idx] = f
    order = sorted(rowsof)
    # cheap quality proxy: reuse the file order after a first light pass
    quality = {}
    for idx in order[::stride]:
        ss = []
        for line in open(rowsof[idx]):
            ss.append(float(json.loads(line)['score']))
        quality[idx] = float(np.mean(ss))
    ranked = sorted(quality, key=lambda i: quality[i])
    q = max(1, len(ranked) // 4)
    tiers = [('worst 25%', ranked[:q]), ('mid 50%', ranked[q:3 * q]),
             ('best 25%', ranked[3 * q:])]
    print(f'\n  --- needle COPY fidelity on failed NIAH rows (score = 0) ---')
    print(f'    {"tier":10s} {"n":>7s} {"emits uuid":>11s} {"mean LCP":>9s} '
          f'{"norm.edit":>10s} {"LCP>=half":>10s}')
    for tname, tidx in tiers:
        L, E, hasu, n = [], [], 0, 0
        for idx in tidx:
            for line in open(rowsof[idx]):
                r = json.loads(line)
                if r['task'] not in NIAH or float(r['score']) >= 1.0:
                    continue
                refs = [x for x in r['references']
                        if re.fullmatch(r'[0-9a-f-]{20,}', x, re.I)]
                if not refs:
                    continue
                ref = refs[0].lower()
                n += 1
                cands = _UUIDISH.findall(r['prediction'].lower())
                if not cands:
                    continue
                hasu += 1
                best = min(cands, key=lambda c: _edit(c, ref))
                L.append(_lcp(best, ref))
                E.append(_edit(best, ref) / len(ref))
        if n and L:
            print(f'    {tname:10s} {n:7d} {hasu/n*100:10.1f}% {np.mean(L):9.1f} '
                  f'{np.mean(E):10.3f} {np.mean([x >= 18 for x in L])*100:9.1f}%')
    print('    (reference uuid = 36 chars; norm.edit 1.0 = nothing in common)')


# ════════════════════════════════════════════════════════════════════════════
# Graded scorer — RULER's substring match is a CLIFF (finding C: a well
# quantized arch lands ~55% of a uuid's characters and scores exactly 0, the
# same as emitting nothing). This recovers the underlying graded signal.
#
#   graded(ref, pred) = max(0, 1 - min_edit(ref, ANY substring of pred)/|ref|)
#
# It REDUCES to the binary scorer: if `ref` is a substring of `pred` the
# minimum is 0 and the score is exactly 1.0. Task aggregation is unchanged —
# mean over references (string_match_all) or max over aliases (PART_TASKS).
#
# min_edit-to-any-substring is computed with Myers' bit-vector algorithm
# (O(|pred|) word ops for |ref| <= 63), which is exact, not a heuristic.
# ════════════════════════════════════════════════════════════════════════════

def myers_substring_dist(pat, txt):
    """Minimum Levenshtein distance between `pat` and any substring of `txt`.
    Myers (1999) bit-vector semi-global search. |pat| must be <= 63."""
    m = len(pat)
    if m == 0:
        return 0
    if m > 63:                                  # fall back for long refs
        return _edit_substring_dp(pat, txt)
    peq = {}
    for i, c in enumerate(pat):
        peq[c] = peq.get(c, 0) | (1 << i)
    mask = (1 << m) - 1
    top = 1 << (m - 1)
    pv, mv, score, best = mask, 0, m, m
    for c in txt:
        eq = peq.get(c, 0)
        xv = eq | mv
        xh = ((((eq & pv) + pv) ^ pv) | eq) & mask
        ph = (mv | (~(xh | pv) & mask)) & mask
        mh = pv & xh
        if ph & top:
            score += 1
        elif mh & top:
            score -= 1
        ph = (ph << 1) & mask
        mh = (mh << 1) & mask
        pv = (mh | (~(xv | ph) & mask)) & mask
        mv = ph & xv
        if score < best:
            best = score
    return best


def _edit_substring_dp(pat, txt):
    """Reference O(|pat|*|txt|) DP for the same quantity (free start/end on
    txt). Used for |pat| > 63 and by the self-test."""
    prev = [0] * (len(txt) + 1)                 # free start
    for i, pc in enumerate(pat, 1):
        cur = [i]
        for j, tc in enumerate(txt, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (pc != tc)))
        prev = cur
    return min(prev)                            # free end


def graded_ref_score(ref, pred, min_len):
    """Per-reference score in [0,1]; 1.0 exactly when `ref` occurs verbatim.

    References shorter than `min_len` are scored BINARY: partial credit on a
    5-letter dictionary word (ruler_cwe/vt/fwe) is mostly noise — 'piano' vs
    'plans' is 3 edits away and would collect 0.4 for nothing.
    """
    r, p = ref.lower(), pred.lower()
    if not r:
        return 0.0
    if r in p:
        return 1.0
    if len(r) < min_len:
        return 0.0
    return max(0.0, 1.0 - myers_substring_dist(r, p) / len(r))


def graded_row_score(row, min_len):
    refs, pred, task = row['references'], row['prediction'], row['task']
    if not refs:
        return 0.0
    sc = [graded_ref_score(r, pred, min_len) for r in refs]
    return max(sc) if task in PART_TASKS else float(np.mean(sc))


def _selftest():
    """Myers vs the reference DP, and the reduces-to-binary property."""
    import random
    random.seed(0)
    al = 'abc-0123'
    for _ in range(400):
        pat = ''.join(random.choice(al) for _ in range(random.randint(1, 20)))
        txt = ''.join(random.choice(al) for _ in range(random.randint(1, 60)))
        a, b = myers_substring_dist(pat, txt), _edit_substring_dp(pat, txt)
        assert a == b, (pat, txt, a, b)
    assert myers_substring_dist('abc', 'xxabcxx') == 0
    assert graded_ref_score('abc', 'xxabcxx', 3) == 1.0
    u = '6581f934-9bcf-41c4-b87e-356038dfe76b'
    assert graded_ref_score(u, 'answer: ' + u, 8) == 1.0
    # one wrong hex digit in a 36-char uuid -> 35/36, not 0
    bad = u[:20] + ('0' if u[20] != '0' else '1') + u[21:]
    assert abs(graded_ref_score(u, bad, 8) - 35 / 36) < 1e-9
    print('  [selftest] Myers == DP on 400 random pairs; binary reduction OK')


def measure_graded(campaign, length, min_len=8, stride=1, corr_csv=None):
    """Re-score every dumped generation with the graded scorer and compare it
    to the binary RULER score that the campaign actually recorded.

    Reports, per (model, length):
      * per-task mean score under both scorers,
      * SPLIT-HALF reliability (Spearman-Brown corrected) of the per-arch
        ranking under each scorer — the direct noise comparison,
      * agreement between the two arch rankings,
      * in-box Kendall tau of the leading proxies against each target, i.e.
        whether the graded target is easier to PREDICT (which is what
        tests/bench_selection_regret.py needs).
    """
    files = sorted(glob.glob(
        f'{campaign}/**/ruler_*_len{length}_s50/per_example_s0.jsonl',
        recursive=True))
    if not files:
        return None
    bin_half, grd_half = {}, {}        # idx -> (half0, half1) RULER-avg
    binv, grdv = {}, {}                # idx -> RULER-avg
    per_task = defaultdict(lambda: [0.0, 0.0, 0])
    for f in files[::stride]:
        idx = int(re.search(r'ruler_(\d+)_len', f).group(1))
        b = defaultdict(list); g = defaultdict(list)
        bh = [defaultdict(list), defaultdict(list)]
        gh = [defaultdict(list), defaultdict(list)]
        for line in open(f):
            r = json.loads(line)
            t = r['task']
            sb = float(r['score'])
            sg = sb if sb >= 1.0 else graded_row_score(r, min_len)
            b[t].append(sb); g[t].append(sg)
            h = r['sample_index'] % 2
            bh[h][t].append(sb); gh[h][t].append(sg)
            pt = per_task[t]; pt[0] += sb; pt[1] += sg; pt[2] += 1
        binv[idx] = float(np.mean([np.mean(v) for v in b.values()]))
        grdv[idx] = float(np.mean([np.mean(v) for v in g.values()]))
        bin_half[idx] = [float(np.mean([np.mean(v) for v in bh[h].values()]))
                         for h in (0, 1)]
        grd_half[idx] = [float(np.mean([np.mean(v) for v in gh[h].values()]))
                         for h in (0, 1)]
    idxs = sorted(binv)
    print(f'\n  --- graded scorer (min ref len {min_len}) over {len(idxs)} archs ---')
    print(f'    {"task":18s} {"binary":>8s} {"graded":>8s} {"delta":>7s}')
    for t in sorted(per_task, key=lambda t: per_task[t][0] / per_task[t][2]):
        sb, sg, n = per_task[t]
        print(f'    {t:18s} {sb/n:8.3f} {sg/n:8.3f} {(sg-sb)/n:+7.3f}')
    B = np.array([binv[i] for i in idxs]); G = np.array([grdv[i] for i in idxs])
    print(f'    {"RULER-avg":18s} {B.mean():8.3f} {G.mean():8.3f} '
          f'{G.mean()-B.mean():+7.3f}')

    def sb_rel(half):
        a = np.array([half[i][0] for i in idxs])
        c = np.array([half[i][1] for i in idxs])
        r = stats.spearmanr(a, c).statistic
        return 2 * r / (1 + r)                  # Spearman-Brown
    rb, rg = sb_rel(bin_half), sb_rel(grd_half)
    print(f'\n    split-half reliability (Spearman-Brown, 25 vs 25 samples):')
    print(f'      binary {rb:.4f}   graded {rg:.4f}   '
          f'({"graded is less noisy" if rg > rb else "no gain"})')
    print(f'    arch-ranking agreement binary vs graded: '
          f'rho={stats.spearmanr(B, G).statistic:.4f}  '
          f'tau={stats.kendalltau(B, G).statistic:.4f}')

    if corr_csv and os.path.exists(corr_csv):
        rows = list(csv.DictReader(open(corr_csv)))
        pos = {int(r['idx']): i for i, r in enumerate(rows)}
        keep = [i for i in idxs if i in pos]
        mem = np.array([float(rows[pos[i]]['memory']) for i in keep])
        o = np.argsort(mem)
        wins = [o[k:k + 10] for k in range(0, len(o) - 9, 5)]
        if not wins:
            print(f'\n    (only {len(keep)} archs kept — need >= 10 for the '
                  f'in-box tau table; rerun with a smaller --stride)')
            return dict(binary=binv, graded=grdv)
        Bv = np.array([binv[i] for i in keep]); Gv = np.array([grdv[i] for i in keep])
        cand = [c for c in rows[0]
                if c.endswith(('_pp512_s128', '_pp128_s32', '_pp32_s8'))
                and not c.startswith(('ruler', 'longbench'))]
        print(f'\n    in-box Kendall tau of leading proxies vs each target:')
        print(f'      {"proxy":34s} {"binary":>8s} {"graded":>8s}')
        sc = []
        for c in cand:
            v = np.array([float(rows[pos[i]][c]) for i in keep])
            if not np.isfinite(v).all():
                continue
            tb = np.nanmean([stats.kendalltau(v[w], Bv[w]).statistic for w in wins])
            tg = np.nanmean([stats.kendalltau(v[w], Gv[w]).statistic for w in wins])
            sc.append((c, tb, tg))
        for c, tb, tg in sorted(sc, key=lambda x: x[1])[:8]:
            print(f'      {c:34s} {tb:+8.3f} {tg:+8.3f}')
        if sc:
            print(f'      {"MEAN over these proxies":34s} '
                  f'{np.mean([x[1] for x in sc]):+8.3f} '
                  f'{np.mean([x[2] for x in sc]):+8.3f}')
    return dict(binary=binv, graded=grdv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='both',
                    choices=['llama', 'qwen', 'both'])
    ap.add_argument('--examples', type=int, default=0)
    ap.add_argument('--graded', action='store_true',
                    help='re-score the dumps with the graded scorer and '
                         'compare noise / predictability against the binary one')
    ap.add_argument('--graded_min_len', type=int, default=8,
                    help='references shorter than this stay BINARY (partial '
                         'credit on a short dictionary word is noise)')
    ap.add_argument('--stride', type=int, default=1,
                    help='subsample archs in --graded mode')
    ap.add_argument('--no_copy', action='store_true',
                    help='skip the needle copy-fidelity second pass')
    a = ap.parse_args()
    todo = (['qwen', 'llama'] if a.model == 'both' else [a.model])
    for m in todo:
        for L in (16384, 32768, 65536):
            if a.graded:
                _selftest()
                r = measure_graded(CAMPAIGN[m], L, a.graded_min_len, a.stride,
                                   os.path.join(CAMPAIGN[m], 'correlation.csv'))
                if r:
                    print(f'  ^^ {m.upper()} @ {L}')
                continue
            res = scan(CAMPAIGN[m], L, keep_examples=a.examples)
            if res:
                report(f'{m.upper()} @ {L}', res, a)
                if not a.no_copy:
                    copy_fidelity(CAMPAIGN[m], L)


if __name__ == '__main__':
    main()

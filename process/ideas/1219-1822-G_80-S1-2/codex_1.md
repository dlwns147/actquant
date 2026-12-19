## What the first trial contradicted

A1 assumed that excluding heads with statistically detectable, horizon-threatening state growth would improve accuracy by 3 percentage points over DB7. It lost 1.94 points on MATH and 1.37 on ZebraLogic, missing by **4.94 and 4.37 points**. Its matched sham beat it by 4.46 points on MATH, simultaneous 95% CI [1.86, 7.06]. The growth measurement identified real instability, but its allocation priority failed.

B1 assumed that complete-plan teacher JS would recover answer ordering. Its ordering errors were 30% and 20%, against 15% predicted. It ranked A1 ahead of the sham on both tasks. Even switching to the matched W4/K3 reference preserved that mistake. B1's gains over DB7 remain unresolved.

The first visible failure is usually failure to finish. A1's MATH cap rate exceeded the sham's by 4.41 points, while accuracy among finishers differed by only 0.3 points. Retrieval was nearly flat across all five plans. This weakens general information loss as the explanation for the **local** ordering error. G7's Zebra finishers were substantially worse, so that conclusion does not extend to the entire published-baseline deficit.

Sources are E-0168 `results/probes/p3.md`, `p4.md`, `score/extra.md` and the locked forecasts. MATH was selected from A0-stopped strata. Only 40/546 Zebra puzzles had both dimensions 4–6.

## C1 — The objective misses the direction of the decision to finish

A head can accumulate enormous state error while contributing little to the choice between ending deliberation and checking again. Conversely, a small readout perturbation can consistently favor another check. A1 spends bits on the former even when the latter determines completion. B1 averages divergence over eight forced WikiText prefixes, where these decisions receive little weight.

For a given deliberation history, let \(p\) denote the probability of exiting reasoning and \(q\) its quantized counterpart. The relevant change in exit odds is

\[
d=\log\frac{q(1-p)}{p(1-q)}.
\]

Two options with equal local JS can move these odds in opposite directions. The option preserving exit probability at teacher-supported transitions should win when repeated deferral consumes the remaining budget. This calls for a directional, history-conditioned criterion.

In E-0168 `score/pairs12.md`, algebra/1051 reaches 21 under A1 and continues reconsidering it. DB7 does the same with −665 on algebra/1072 and 14 on algebra/1106. Algebra/1061 actually exits thinking before truncation, which a pure reasoning-exit account misses.

**Prediction.** The MATH A1–sham excess is approximately \(1,860\times0.0441=82\) caps. Transferring E-0153 p5's measured 48.2% net right-conclusion share predicts **40 excess capped traces already stating the right answer**. The older detector's strict boxed-only share was just 7.2%, so use its locked conclusion detector and audit misses. A negligible net excess of such cases would refute this transfer.

**Share — guess:** 2.13 of 4.46 MATH points, from \(4.41\times0.482\). Answer statements alone cannot establish causal exit suppression.

## C2 — The objective misses accumulated delay before reaching a solution

A different failure starts earlier. An exchange can lower average teacher divergence by improving predictable tokens while damaging a few choices that advance the reasoning. Each diversion adds another derivation or rereading. The model may retain normal stopping behavior once it has solved the problem, yet arrive too late.

Let \(T\) be tokens to a stable solution, \(F\) the remaining tokens needed to finish, and \(L=16,384\). The relevant risk is

\[
P(T+F>L).
\]

Mean divergence cannot order two plans when the lower-mean plan concentrates errors on transitions with large downstream delays. A criterion weighting decisions by expected remaining work would favor the other plan. This differs from C1 even if both produce identical cap rates.

Algebra/1061 illustrates an answer being written too late. E-0136 counting_and_probability/291 capped under G7 in both seeds, while A7 finished correctly in 6,923 and 10,741 tokens. Those records establish delay or noncompletion, but cannot locate its onset. Early correct conclusions followed by prolonged checking remain unexplained by a pure arrival-delay account.

**Prediction.** E-0153 p5 found 48.2% of the net cap gap already stating the right conclusion. Its complementary accounting predicts \(82\times0.518=42\) excess caps without a detected right conclusion. Crucially, C2 predicts **approximately 42 fewer arrivals by the deadline**, whereas pure C1 predicts zero arrival deficit. Audit the full A1 and sham generations for first correct conclusions, including unboxed solutions. Comparable arrival rates with substantially different subsequent completion rates would refute C2.

**Share — guess:** up to 2.28 MATH points from this detector partition. Seven of twenty historical detector misses actually contained correct values, so this estimate could be substantially high. Neither attribution is measured on E-0168. Verdict answers serve only to discriminate causes.

```causes
causes:
- {id: C1, mechanism: "State growth and mean JS overlook signed suppression of reasoning exit after a solution.", predicts: "40 excess right-conclusion caps, E-0168 cap contrast times E-0153 p5 share", rival_predicts: "Pure arrival delay gives no excess after matched solution arrival.", refuted_by: "A1-sham full traces show equal conditional completion after comparable early conclusions.", share: "2.13 MATH pp (guess)"}
- {id: C2, mechanism: "Mean divergence underprices early decisions that add substantial downstream reasoning time.", predicts: "42 fewer detected solution arrivals by deadline, E-0168 cap contrast times E-0153 p5 complementary share", rival_predicts: "Pure exit suppression gives zero arrival deficit.", refuted_by: "Audited A1-sham first-solution timing agrees while subsequent completion differs.", share: "Up to 2.28 MATH pp under detector partition (guess)"}
```
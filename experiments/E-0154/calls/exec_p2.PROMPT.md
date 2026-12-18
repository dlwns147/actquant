# E-0154 p2 — do the few dominant token positions cause C_w's wrong pair orders?
Basis: reading process/readings/E-0154-p1
Follows: next
Open items: reading E-0154-p1 next: "기존 cw 배열만으로 영향도 분해를 한 번 수행한다. 각 스트림에서 계획별 상위 두 위치의 출현 빈도로 공통 두 위치를 정확도와 무관하게 고정한다. 각 계획쌍의 원래 비용 차이 D를 그 위치의 기여 H와 나머지 R로 정확히 분해한다." -> done whole here -> decides whether the concentration account is kept (a derivation on finite-sample dominance) or dropped.
Advances: G-80 state cost model — theory (why the accumulated readout cost misorders 7 MB plans)
Already measured: E-0154 p1 (results/probes/p1.md): C_w 0.681 vs Eq. 8 2K 0.638, unresolved; two positions carry 51 % of C_w per stream and plan; 12 of the 109 pairs with |d| >= 10 points have the wrong sign, 9 of them shared with Eq. 8. Open fact: whether those positions cancel in pair differences.
Plan: p2 is the last look at the C_w arrays. R is an influence diagnostic, never a new score: no Spearman of R is to be reported as a candidate and nothing is tuned.
Grounding: none — decomposition of our own stored arrays.
Analysis: D_AB = H_AB + R_AB exactly, where H sums the two fixed positions of each stream. A large share of the absolute cost does not imply a large share of the difference, because the gradient at a position is common to all plans. Unknown: how often sign(D) != sign(R), in wrong and in right pairs.
Derivation: rwe1 A3
Contrast: sign changes (D vs R) in the 12 wrong pairs vs the 97 right pairs with |d| >= 10 points
Reference: the stored pooled C_w pair differences of results/p1_scores_frozen.json (the decomposition must reproduce them)
Added: none
Prediction: the fixed positions flip the sign mainly in wrong pairs, vs strongest alternative: they cancel in the differences and the same pairs stay wrong in R.
Stop if: H + R does not reproduce the frozen pair differences to 1e-6 relative -> report and stop. First step: P73HX0 vs P73HX1017 (reported per-stream differences -2.15 / +0.02 / +0.57 / +0.04).
Executor: sonnet. CPU only. Arrays: gs15 /SSD/actquant_rloop/E-0154/out/main_s{0..3}/*_pert-1.npz (key cw, layers x tokens); access `ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 '...'` (or through `docker exec -i aqrl_main bash -s`); one script, under a minute, at most 8 processes. Accuracy: ../E-0153/results/p3_lock.json + p4_rule.json through code/score154.py's reader. Never use pgrep / pkill, never search the filesystem, no GPU.
Work:
 1. Per stream fix the two positions most often in the plans' top two (ties: larger mean share), before reading accuracy; save them.
 2. H, R, D per pair and stream and pooled; check the identity; the first-step pair in full.
 3. The sign-change rate in wrong vs right pairs, with a plan-level resampling interval for the difference, and leave-one-plan-out; list the 12 wrong pairs with D, H, R and whether Eq. 8 2K is wrong too; the 9 shared ones apart.
Results (decided before the run): flips clearly more common in wrong pairs and over several plans -> a derivation of when finite-sample squared sensitivity is dominated by single positions. R keeps the same errors -> the concentration account is dropped. Unclear or resting on one plan -> dropped as a basis for score development, cause left open.
Write results/probes/p2.md (English, answer first), one section in report.md. Do not commit. Clean temp files.

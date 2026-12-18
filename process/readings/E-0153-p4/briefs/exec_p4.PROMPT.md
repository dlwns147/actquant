# E-0153 p4 — can one score per plan order the locked 7 MB pairs, and what is the ceiling?
Basis: reading process/readings/E-0153-p3
Follows: next
Advances: G-80 state cost model — prediction (sets the comparison rule and ceiling for the rwe1 retrodiction)
Already measured: E-0153 p1 (signs on 496 pairs), p2 (cap decomposition), p3 (results/probes/p3.md: lock of 22 plans / 211 pairs, Eq. 8 2K Spearman 0.639, detectable gain +0.26, simulated ceiling 0.984). Open fact: whether the measured pair differences are consistent with a single score per plan, since each pair used its own shared cells.
Plan: p4 is the last analysis of this archive before the rwe1 forecast; it fixes the cell rule or ends the single-score use of the archive. No further probe on these records without a frozen rwe1 score.
Grounding: none — records on our own plans.
Analysis: with one common cell set and fixed weights, d_AB + d_BC + d_CA = 0 holds identically, so cycles vanish by algebra there and are NO evidence for a single score. The informative quantities are: how far pair-specific cells break the identity, how much the pair order changes on common cells, how many cells remain, and how much of the order repeats across independent items / seeds / jobs.
Derivation: none — evaluation set
Feeds: rwe1 — the cell rule and the ceiling its retrodiction is judged against.
Prediction: common cells keep the 7 MB order (Spearman between pair-specific and common-cell differences >= 0.9) and leave room for a +0.26 gain, vs strongest alternative: p3's simulation understates cell and job variation, so the ceiling falls below 0.90.
Stop if: fewer than 5 plans share at least 60 (item, seed) cells -> report the largest usable plan / cell sets and stop.
Executor: sonnet. CPU only on this login node (gsai-login-2, 14 GB memory cap for the user): at most 4 processes, 4 GB in total, each script about a minute; split independent parts. No GPU, no Slurm job, no new scores. Never search the filesystem; never use pgrep / pkill. python3 has numpy 2.0 and scipy 1.13.
Start from: code/p3_ana.py (metrics, plan bootstrap) and code/p3_lock.py (record layout). Input: results/p3_lock.json only (body sha256 45cfed69f3853e4d665ac89c1be459a5527dd526264a2886398bee2d01c30509: verify it first, with the same serialization p3_lock.py used). Raw generations are on gs15 and are not needed. Keep: results/p3_lock.json, unchanged.
Work:
 1. First step of the reading: for the triangles of the locked 7 MB pairs, count cells shared by all three plans; compare d_AB + d_BC + d_CA on pair-specific cells with its value on the common cells (must be 0: a check of the code).
 2. Cell sets: cells per plan and per pair, the cells common to all 22 plans, and the plan subset / cell set trade-off. Compare pair signs and ranks between pair-specific and common cells; list reversals with their uncertainty (item-cluster resampling, seeds kept inside items).
 3. Repeatability: split items (and, where the records allow, seeds or jobs) into halves; report how well the order repeats. Say plainly if the lock holds no job-level duplicates.
 4. Ceiling: the optimistic Spearman a single score per plan can reach on (i) pair-specific cells, (ii) common cells, computed from the data rather than from p3's simulation. A score fitted to the same differences is in-sample: label it an upper bound and give the split-half version beside it. Never export a fitted score as a candidate cost.
 5. Recompute p3's smallest gain over Eq. 8 2K detectable 80 % of the time under the common-cell rule, with and without the plans built from Eq. 8 (p3's two sets).
Results (decided before the run): ceiling minus Eq. 8 >= detectable gain on common cells -> lock the common-cell rule (write results/p4_rule.json with a sha256) for rwe1; order kept but too few cells -> new plans need a shared item / seed / job design (say how many cells); repeatable constraints cap a single score below that gain -> the archive can only refute.
Write results/probes/p4.md (English, answer first) and one section in report.md. Do not commit. Clean temp files.

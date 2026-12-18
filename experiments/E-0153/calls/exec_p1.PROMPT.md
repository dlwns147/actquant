# E-0153 p1 — which plan score orders equal-memory state plans the way their measured accuracy does? (records only)
Basis: committed process/directives.md D-143 (every model, incl. the incumbent GGA Eq. 8, prediction-checked) and user G-87 (process/goal_sources.md: the score need not be JSD)
Advances: G-80 state cost model — prediction (Eq. 8 and JSD were never scored against accuracy on equal-byte plans)
Already measured: E-0150 p1 (JSD and unit costs; only 4 same-memory joint-vs-fixed accuracy pairs); E-0128 p29 step 4 and p39 (DW82 has the lower JSD, DG82 the higher accuracy). Open fact: over ALL existing equal-byte pairs with accuracy, how often each score has the right sign.
Grounding: none — records on our own plans.
Analysis: a score that follows the byte budget gets high rank correlation across budgets for free, so only pairs at equal bytes and equal KV plan test a state cost. Plans built by minimising a score have that score favour them by construction, so each pair is labelled with the score that built each plan. Unknown: the sign record of each score.
Derivation: none — records; Feeds: Math target (state precision cost) — which observable the cost must predict.
Contrast: GGA Eq. 8 plan cost vs whole-plan JSD vs a simple rule, on the same pairs
Reference: measured paired accuracy on the same items and seeds
Prediction: Eq. 8 has the right sign more often than JSD on equal-byte equal-KV pairs, vs strongest rival: neither exceeds the simple rule (the plan with more bits at long-memory heads, or with fewer 2-bit heads, wins).
Stop if: fewer than 5 equal-byte equal-KV pairs with paired accuracy differ by more than 2 SE -> list them, give no rate.
Executor: sonnet. CPU only, no new run. Never search the filesystem; never use pgrep -f / pgrep -af / pkill. Sources: experiments/E-0128/results/probes/*.md and report.md, experiments/E-0124, E-0132, E-0137, E-0138, E-0142, E-0144, E-0146 results and report.md; per-row accuracies (pu_*.jsonl) where a report names the path (gs15 local /SSD/actquant_rloop/<E>/...). Analysis scripts about a minute, at most 8 processes.
Work:
 1. Inventory BEFORE scoring: every state plan run on generated answers: name, what cost and rule built it, KV plan, state bytes, width histogram, items, seeds, cap, accuracy; then all pairs with state bytes within 0.2% and the same KV plan, same items and cap. Note reused plans (pairs that share a plan).
 2. Commit the list of pairs and the frozen scores per plan (results/p1_scores.json): Eq. 8 2K summed over heads (one table for all plans; name the file), Eq. 8 4K where available, whole-plan JSD where one harness measured both (name the stride), simple rules: count of 2-bit heads; mean width weighted by log memory length; worst-head Eq. 8 cost.
 3. Paired accuracy difference per pair with item-cluster SE and between-job variation where several jobs exist (E-0128 p39 method); pairs below 2 SE are ties, reported apart.
 4. Per score: right signs / decisive pairs, with an exact interval and the note that pairs sharing a plan are not independent; the same without the pairs where the score built one of the plans; Spearman with the accuracy difference. Say how many independent plans stand behind it.
 5. Free signals in the same rows, for later use: cap-hit rate, 64-gram repetition, mean length: does any order the pairs like accuracy? (descriptive only: they are part of the same runs)
Results (decided before the run): a score with interval lower bound > 0.5 without self-built pairs -> candidate target, to confirm on new plans; JSD wrong on most decisive pairs -> JSD is retired as a plan score; too few decisive pairs -> say which plan contrasts are missing to decide.
Write results/probes/p1.md (Korean, answer first) + report.md. Commit only experiments/E-0153. Clean temp files.

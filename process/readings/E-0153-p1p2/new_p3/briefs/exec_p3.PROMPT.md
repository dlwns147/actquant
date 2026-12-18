# E-0153 p3 — lock the archived 7 MB comparison before any new cost is scored, and say what it can resolve
Basis: reading process/readings/E-0153-p1p2
Differs: process/decisions_calls/1218-state-next
Advances: G-80 state cost model — prediction (locks the evaluation set, metric and rivals for derivation rwe1)
Already measured: E-0153 p1 (signs of Eq. 8 2K, long-memory width rule, worst-head cost on 496 pairs), p2 (cap decomposition). Open fact: how large an improvement over the strongest rival the archived 7 MB plans can show at all.
Grounding: none — records on our own plans.
Analysis: pairs share plans, so the independent units are plans, not pairs; with few plans near 7 MB, a better score may be unable to beat the rival detectably. That number, not a new score, is the unknown.
Derivation: none — evaluation set
Feeds: rwe1 — the precision its held-out forecast needs.
Contrast: Eq. 8 2K vs long-memory width rule vs worst-head Eq. 8 cost, on one locked set
Reference: measured paired accuracy on the same items and seeds
Prediction: neither existing score separates from the other on the 7 MB set, vs strongest rival: the long-memory width rule ranks it better than Eq. 8.
Stop if: fewer than 5 distinct plans with paired accuracy lie in 6.5-7.5 MB state bytes -> list them and stop.
Executor: sonnet. CPU only, no new run. Never search the filesystem; never use pgrep / pkill. Use results/p1_scores.json, p1_pairs, p2 csv files and code/ of this experiment. Each script about a minute, at most 8 processes; independent parts in parallel.
Work:
 1. Lock (write results/p3_lock.json with a sha256 BEFORE scoring): all plans in 6.5-7.5 MB with per-item accuracies; for each: widths per head, state bytes, KV plan, builder (which score built it), items, seeds, jobs. Pairs: equal bytes within 0.2%, same KV, shared items. Secondary set: D82, DG82, DW82 at 9 MB.
 2. Metric: Spearman between score difference and paired accuracy difference over ALL locked pairs (no significance filter), sign accuracy on decisive pairs reported beside it; uncertainty by resampling PLANS (cluster bootstrap), plus leave-one-plan-out. Report the rivals on it, with and without the plans each rival built.
 3. Resolution: by simulation on the locked plans and their real paired noise, the smallest gain in Spearman over the best rival that the plan bootstrap would detect 80% of the time; also the ceiling: the Spearman a perfect score would reach given the accuracy noise. Say plainly whether the archive can confirm, only refute, or do neither.
 4. Feasibility facts for the later replay, from code reading only: which file applies the GGA+PW state codec in the fq125 path, where the layer's gated projected recurrent output can be captured, whether 16K forward with 8 plans per GPU fits, whether a backward pass over 16K tokens has been run (files, memory, time if logged). "not found" is a valid answer.
Results (decided before the run): detectable gain <= ceiling minus best rival -> the archive is the retrodiction test for rwe1; otherwise the archive can only refute, and the confirmation needs new plans (state how many).
Write results/probes/p3.md (English, answer first) and add to report.md. Commit only experiments/E-0153. Clean temp files.

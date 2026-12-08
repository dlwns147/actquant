# Blind review: S1 candidates A and B on the json_kv retrieval claims (iteration 35, main thread)

## Summary

Both candidates address the same four focus claims about json_kv, HELMET's synthetic key-value retrieval task, in which the model must copy back the value stored under a queried key:
- **C-0043:** two compressed keys collide.
- **C-0054:** a favoured context position captures queries meant for other keys.
- **C-0055:** the model finds the right record but corrupts the multi-token copy of its value.
- **C-0056:** retrieval contributes too little at the target budgets (5.155 and 5.762 GiB) to explain the knapsack's wins.

Both put a zero-GPU archive audit of C-0056 first. I found no fatal flaws and no fabricated citations in either.

I prefer **B**. It uses archived observations that A ignores: json_kv is at ceiling at both target budgets, and s0le (the project's J-search pick) leads there on points. B also adds a zero-GPU classification of the archived wrong answers, which can falsify C-0043 and C-0054 together, or C-0055 alone, before any GPU is spent. A has one real advantage: its crossed probe keeps the two-query collision counting rule that the ledger registered for C-0043, and B's Proposal 3 drops that rule.

I checked B's key numbers against the bundle. `context/codex_rounds/R18_review_by_codex.md` says: "s0le scores 199/200 at each, versus 197 and 198 for knapsack". That matches B's 99.5 vs 98.5 at 5.155 GiB and 99.5 vs 99.0 at 5.762 GiB.

---

## Candidate A

### Fatal flaws
None. Its proposals are admissible, the hypothesis predictions differ across the competing claims, and it builds no configurations derived from the knapsack.

### Evidence problems
- **It treats C-0056 as open when the archive already settles its direction.** A says the historical record "alone cannot explain a win at either target budget" and asks to set the threshold "before opening the paired outputs". The paired json_kv outputs at 5.155 and 5.762 GiB have already been read and reported: s0le 199/200 at both budgets, knapsack 197 and 198 (R18 review by Codex, and `context/PROJECT_recent.md`). So the threshold is not blind. A does not disclose this, and its outcome "retrieval contributes materially" is effectively ruled out before the audit runs. This misstates how much the audit can teach, but it does not change the recommendation.
- No citations are given, so there is nothing to check for fabrication. The 19.0-point json_kv gap at 4.548 GiB is in the bundle (CHARTER §6 and `RESEARCH.md` C-0006).

### Fixable weaknesses
1. **It skips the existing evidence for C-0055.** The ledger already records the following at 4.548 GiB:
   - 69 of the 178 items whose first gold token is teacher-forced top-1 still fail in generation;
   - gold-span log-probability separates success from failure with AUROC (area under the ROC curve) 0.952, against 0.675 for first-token margin (`context/LEDGER.md`, Dec 2 AUDIT1);
   - C-0006 already describes s0le's losses as "suffix copy errors".
   
   A's synthetic probe is designed as if the three accounts started level. It should state this prior and say which outcome would overturn it.
2. **It misses a cheaper discriminating step.** Nobody has classified the archived *generated* wrong answers at 4.548 GiB. The classes would be: another record's value, a near-miss of the gold value, or a format failure. This costs nothing and tests C-0055's second registered prediction directly ("excess wrong answers … closer in edit distance to the gold payload"). A goes straight to 8 GPU-h without it.
3. **There is no FP16 arm and no negative-control budget in Proposal 2.** Without FP16 there is no reference for the probe's baseline difficulty. Without a target-budget arm (where the archive shows no gap) there is no check that the arm differences are specific to 4.548 GiB.
4. **Key similarity has only two levels ("near" and "far").** C-0043's added prediction is that collisions rise as key edit distance falls. Two levels cannot show a trend or separate it from noise at 32 base pairs.
5. **It ignores the charter's "no significant loss at any other budget" criterion.** The macro at 4.548 GiB is −1.31 [−2.62, +0.04]. A retrieval mechanism there could matter for that criterion even if C-0056 holds, which is a better reason to keep studying 4.548 than A gives.

### Unique value
- **The two-query joint counting rule.** For each base pair and arrangement, A counts whether *both* queries return the same record's complete payload. This is the counting rule registered for C-0043 (iteration-30 notes) and should survive into the synthesis.
- The four-scripted-responder known-answer check for the scorer: always the first slot, always a designated key's payload, and correct identifying token followed by a damaged suffix.
- Counting only independent base pairs (not reorderings) as draws, and payloads that share an opening token before a unique identifying token, checked with the real tokenizer.
- The arithmetic check for the contribution: equalise the two arms' json_kv scores with all weights fixed and confirm the macro difference drops by exactly the calculated contribution.

### Clarity
- It gives no numbers for the json_kv scores themselves at the target budgets, so a reader cannot see why the question might already be decided.
- The term "material share" is defined only through a threshold A calls "a proposed interpretation". That is fine, but the threshold values (about 0.22 and 0.27 macro points) are never stated.

---

## Candidate B

### Fatal flaws
None.

### Evidence problems
- **The "88 % of failures" figure is misattributed.** B attributes "the teacher-forced gold first token is top-1 on 88 % of items [s0le's failures]" to LEDGER AUDIT1 and PROJECT_recent 12-02 00:57. LEDGER AUDIT1 actually reports 69 failures among 178 first-token-correct items. The 88 % figure appears in `context/codex_rounds/R10_BRIEF.md`, which is marked "do not trust". It also does not obviously agree with the archived counts: s0le fails 82 of 200 items at 59 %, and 69/82 is about 84 %. This is minor, and the qualitative fact (most failures start correctly) is supported. The synthesis should cite the 69/178 count instead.
- **The paired intervals are not in the bundle.** The intervals for json_kv at the target budgets ([−3.0, +0.5] and [−2.5, +1.0]) and the 50-versus-12 split of exclusively correct items at 4.548 GiB are attributed to `save/rule/all_budget_task_tokens.json`, which is not in the bundle. They are consistent with the 199/200 versus 197/198 counts that are in it. I would treat them as plausible but unverified, not fabricated.
- **The citation handling is correct.** B says it did not re-verify arXiv:2307.03172 (Lost in the Middle) and leaves it out of any refs block, as rule 2 requires.

### Fixable weaknesses
1. **Proposal 3 always queries key A.** This makes C-0043's registered joint event (both queries returning the same record) unmeasurable, which weakens the C-0043 vs C-0054 discrimination. It should adopt A's two-query design.
2. **The "rival-record token at the same index" signature in Proposal 2 needs a chance baseline.** json_kv values are random hex/UUID-like strings. A rival record's value often shares the token at a given index by chance. Without the chance rate, "breaks are rival tokens" cannot be read.
3. **The archive classification may lack position variation.** The C-0043 vs C-0054 rows of Proposal 1 (gold-record position quintile, rival index) assume the archived HELMET json_kv prompts vary the gold record's position enough to estimate a position profile from about 50 excess errors. That is unknown. The cheapest check is to tabulate gold-record position over the 200 prompts before interpreting the profile.
4. **It treats 4.548 GiB as irrelevant once C-0056 holds.** That conflicts with the charter's "no significant loss at any other budget" criterion (see weakness 5 under A).
5. **Its throughput figure is a guess.** It estimates about 8 GPU-h for 5,120 prefills at 16K plus teacher forcing. Like A, it should mark this as unverified and add a hard stop.

### Unique value
- **Quoting the ceiling result** (s0le 199/200, knapsack 197 and 198), which turns C-0056 into a near-certain confirmation, plus an honest note that the threshold was set after the data were seen.
- **The error-identity classification of archived generated answers at 4.548 GiB:** rival record (R), near-miss (N), format (F), other (O), with the first-wrong-token index and a symmetric check on the knapsack's own exclusive losses. This is the best information per GPU-hour in either candidate, and its "mostly F" branch could produce a genuinely new observation (format collapse).
- **The teacher-forced per-token profile,** with a zero-GPU route if the stored logit file already has per-token rows, and a known-answer check against the stored gold-span means (s0le −6.06, knapsack −2.23).
- **Conditional sequencing.** The synthetic probe runs only if the archive shows rival-record errors.
- **Extra arms and controls in the synthetic probe:**
  - a 5.155 GiB negative-control arm;
  - an FP16 arm;
  - an identical-key control set that forces a true collision;
  - a four-level key-similarity sweep.
- **Rule compliance:** it explicitly refuses to use G-0143 (the forbidden json_kv part swap) and names G-0065 (the closed synthetic key-value retrieval selector) as the nearest earlier attempt.
- **A cross-thread note** that T06/C-0034 (key precision predicts retrieval loss) has no retrieval loss to predict at the target budgets.

### Clarity
B is generally clear. Two small points:
- The 1/8 weight for the json_kv family is flagged as unconfirmed, which is good. The final upper bounds (+0.06 and +0.13 macro points) depend on it, so the dependency should be repeated where those bounds appear.
- "Class N" is defined well, but the normalised edit distance should name its unit (characters or tokens).

---

## Head-to-head judgment

B is more useful for the next step:
- It uses observations already in the archive to show that C-0056 is all but settled.
- It adds a zero-GPU classification that tests C-0055's archive prediction and the shared rival-record prediction of C-0043 and C-0054.
- It gates the 8 GPU-h synthetic probe behind those results.

A's main extra is the two-query joint collision count, which belongs in B's Proposal 3. Neither candidate is invalidated, and neither has a suspected fabrication. B's "88 %" figure is a misattribution, not an invention.

```verdict
preferred: B
fatal:
  A: []
  B: []
fabrication_suspected:
  A: []
  B: []
```
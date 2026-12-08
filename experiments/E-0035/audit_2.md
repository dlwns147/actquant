# Audit E-0035

## Recomputed verdict

**HOLD.** The submitted `transfer` rows mechanically produce **KILL**. The only passing row is `same_pick = 1`, but the two selectors locked before dense evaluation chose **different** allocations. All four dense-worker logs identify ordinary allocation 3 and skipped allocation 5. The finalizer later compared allocation 3 with itself. Restoring the locked choices gives `same_pick = 0`. Strict dense exact match is zero for both choices on all 128 queries, so neither the loss rule nor the win rule passes.

| Registered row | Submitted value | 95% reference-scorer interval | Threshold | Result using locked choices |
|---|---:|---:|---|---|
| Win · `pick_gain_pp` | 0 pp | [0, 0] pp | > 10 pp | Fails. Registered likelihood-ratio interval [−1.4894, 1.4894] pp |
| Win · `pick_gain_lcb_pp` | −1.4894 pp | [−1.4894, −1.4894] pp | > 0 | Fails |
| Win · `rho_skipped` | −2 sentinel | [−2, −2] | > 0.60 | Fails. Scientific correlation undefined |
| Win · `rho_gain` | −2 sentinel | [−2, −2] | > 0.20 | Fails. Scientific difference undefined |
| Kill · `pick_gain_ucb_pp` | 1.4894 pp | [1.4894, 1.4894] pp | < 0 | Fails |
| Kill · `same_pick` | 1 | [1, 1] | > 0.5 | **Fails after correction.** Locked value 0, interval [0, 0] |

I recomputed the strict gain and its intervals. With zero discordances in \(n\) pairs, the registered likelihood-ratio interval has endpoints \(\pm100[1-\exp(-3.84145882/(2n))]\) pp. It includes zero and excludes the +10 pp threshold. Resampling the 128 observed differences always returns zero. Each remaining engine row contains one aggregate unit, so its bootstrap interval repeats its value. The `same_pick` discrepancy is directly checkable from the hashes and has no sampling uncertainty. Constant strict rankings make every rank resample undefined, consistent with the 2,000 undefined replicates recorded in `metrics.json`.

## Per level and outputs

There is one task, one checkpoint and one fixed eight-allocation pool. **Every allocation** scored 0/64 under ordinary calibration, 0/64 under skipped calibration and 0/128 under dense evaluation on whole-response exact match. Thus the submitted numbers agree with `metrics.json` for the retrospectively selected pair. Its conflict is with the prospective lock.

| Dense `by` level | Paired queries | Strict gain | Bootstrap 95% | Recomputed likelihood-ratio 95% |
|---|---:|---:|---:|---:|
| Even | 64 | 0 pp | [0, 0] | ±2.96 pp |
| Odd | 64 | 0 pp | [0, 0] | ±2.96 pp |
| 000–031 | 32 | 0 pp | [0, 0] | ±5.83 pp |
| 032–063 | 32 | 0 pp | [0, 0] | ±5.83 pp |
| 064–095 | 32 | 0 pp | [0, 0] | ±5.83 pp |
| 096–127 | 32 | 0 pp | [0, 0] | ±5.83 pp |

The reference scorer has no subgroup units for the five aggregate rows. Reconstructing them within each level gives the lower and upper endpoints shown above, undefined strict rank statistics throughout, and the same two distinct pre-dense hashes throughout. Strict dense split-half rank agreement is also undefined.

The generated text explains the accuracy floor. On dense query `12097/1`, allocation 3 generated 32 tokens beginning “The value for r12097-1-0 is 7fbef580f36a7954.” It retrieved the correct value inside prose. The first gold-token logit rose from 16.625 at prompt end to 32.75 at the value boundary, and the teacher-forced gold-span log probability was −0.000051. On `12097/3`, allocation 4 generated 35 tokens and copied only the first five characters correctly before diverging. Its boundary gold logit was 33.0, but its gold-span log probability was −6.51. Allocation 7 had 127 malformed dense responses and one prefix/suffix error. Gold-versus-competitor margins were unrecorded.

The parsed-value diagnostic distinguishes the allocations even though all strict scores tie. In allocation order 0–7, parsed correct counts were **57, 40, 64, 64, 54, 64, 64, 0** for ordinary calibration, **52, 23, 38, 61, 50, 62, 60, 0** for skipped calibration, and **119, 98, 93, 119, 85, 120, 103, 0** for dense evaluation. These calibration counts reproduce the prospective picks, including the ascending-hash tie-break for ordinary. On dense queries, skipped won seven parsed comparisons and lost six, a gain of **0.78125 pp**. The reported parsed gain interval was [−4.983, 6.628] pp. Parsed rank agreement was 0.8623 for skipped and 0.6444 for ordinary, a difference of 0.2179 with reported interval [−0.0336, 0.3480]. I inspected those diagnostic intervals without rerunning their numerical procedures. The parsed gain was zero on even queries, +1.5625 pp on odd queries, and confined to block 000–031. It also yields HOLD.

## Validity

- **PASS — Coverage.** All 2,048 distinct layout–allocation–query outputs are present, with 64 queries per calibration layout and allocation and 128 dense queries per allocation.
- **FAIL — Production scorer and prospective lock.** The finalizer uses the registered whole-stripped-response comparison. `lock.py` used the runner’s parsed-value `exact_match` to freeze the choices. The finalizer then independently reselected both arms using `smoke_text_match` and checked the lock only for the parsed diagnostic. This changes the decisive row.
- **PASS — Fit/evaluation separation.** Calibration uses `11997/0–63`, dense evaluation uses `12097/0–127`, and smoke uses `11897/0`. The full runner checks the lock before generating dense items. The retrospective strict selection uses calibration scores only.
- **PASS — Matched baseline.** Both short arms have the same queries, token hashes, 16,320 physical tokens, eight allocations and greedy decode budget. The skipped arm shifts tail and decode rotary indices by 8,192. Dense prompts occupy 24,512 slots. Worker records report a common Qwen3-8B, A100-80GB, bfloat16 and native quantization path.
- **PASS — Registered rivals measured.** Dense content and occupancy vary together as designed. The strict floor prevents dense rankings from distinguishing that account from weak allocation separation. Parsed dense split-half agreement was 0.8982.
- **PASS — Job exits.** All 12 launches in experiment `jobs.jsonl` have end records matching their log timestamps and recorded return codes, including two failed sanity attempts. Four additional earlier dense submissions, IDs 1719154–1719157, appear in `submitted.jsonl` only. Their scheduler dispositions could not be established from the supplied files.
- **PASS — Preregistration lock.** The recomputed SHA-256 is `9395ce680cce19632c6349affe8a5636add20ebb36034ab8431b02ab6660c8f2`, matching `prereg.lock`.
- **PASS — Recorded smoke and geometry.** The embedded one-item log records zero-gap parity. A100 sanity rows for allocations 0 and 4 confirm identical replay tokens, zero first-gold-logit difference, matching tails and the 8,192-slot occupancy difference. The projected cost was 11.42 GPU-hours and 2.86 wall-hours, within budget. The records are in `results/jobs/` and `results/raw/`.
- **FAIL — Complete sanity verification.** Successful A100 sanity and full jobs invoke the same runner path, and the supplied source uses common generation and forward functions. The manifests do not establish byte-for-byte runner identity. Parser fixtures are recorded. I found no execution record for the registered known-ranking, constant-ranking and paired win/loss/same-pick analysis fixtures. Those fixtures bear directly on the decision logic.
- **PASS — Citations and figures.** The preregistration relies on no titled external publication. There are no result figures to reconcile. The supplied pool accounting falls inside the registered memory band. The source archive was outside the audit packet, so I could not independently verify which eight of the 118 eligible candidates were largest.

```audit
pass: false
verdict: hold
interval: "Locked-pick strict dense gain 0 pp; paired likelihood-ratio 95% interval [-1.4894, 1.4894] pp across 128 queries."
blocking:
  - class: D
    flip: "kill -> hold"
    bound: "All four dense workers opened a lock naming ordinary allocation 3 (65e7c12c9bbb…) and skipped allocation 5 (9eb24d6d3a59…). Their identity indicator is 0. Both scored 0/128 strict dense exact matches."
    finding: "The only kill row compares retrospectively reselected hashes. All eight strict calibration scores tied in each layout, so the finalizer assigned allocation 3 to both arms after dense evaluation."
    fix: "Derive same_pick and dense arm membership directly from the pre-dense lock. Record its parsed-scoring deviation, retain the strict tie as a retrospective result, and report HOLD for this run."
nonblocking: []
```
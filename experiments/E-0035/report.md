status: done        # running | smoke_pending | done | failed | infeasible | blocked

# Report E-0035 — Skipped-position calibration transfer

**Score (scripts/score.py → verdict.json): `kill`.** problems: none · lock_ok: true · 0 of 4 win rows met, 1 of 2 kill rows met (same_pick).

Decision rows now use the registered exact match: the whole stripped response equals the answer (runner field
`smoke_text_match`). Both picks were recomputed from it with the locked ascending-hash tie-break (fix round 2, after audit_1).

| role | metric (group transfer) | rule | value (registered scoring) | status | parsed-value diagnostic (group parsed_diag, not scored) |
|---|---|---|---|---|---|
| win | pick_gain_pp | > 10 | **0.00** (n=128; bootstrap 95% [0, 0]) | not met | +0.78 |
| win | pick_gain_lcb_pp | > 0 | **-1.49** (LR inversion, 0 discordant pairs) | not met | -4.98 |
| win | rho_skipped | > 0.60 | **undefined → -2** (constant ranking: every rate is 0) | not met | 0.862 |
| win | rho_gain | > 0.20 | **undefined → -2** | not met | 0.218 |
| kill | pick_gain_ucb_pp | < 0 | **+1.49** | not met | +6.63 |
| kill | same_pick | > 0.5 | **1** (both picks = pool 3 `65e7c12c9bbb…`, by hash tie-break among 8 allocations tied at 0) | **met** | 0 (pool 3 vs pool 5) |

**Registered exact match is 0 in all 2,048 cal + dense rows (and in the 8 sanity rows).** Every calibration rate is
0, so both selectors reduce to the ascending-hash tie-break over all eight allocations. They pick the same allocation
by construction, not from any calibration evidence. The kill row is met mechanically. Neither layout affects it.
Two causes, from the outputs:
1. Replies are prose ("The value for r…-0 is <answer>. …") in 1,517 of 2,048 rows. 1,475 of these contain the answer. Across all rows, 1,490 contain the answer and 0 equal it.
2. The registered stop rule (prereg smoke `score()`: break when `"\n" in text.strip()`) fires only after a
   non-whitespace token follows the newline. So a stripped reply that stops on the newline always carries trailing
   text. The 15 replies whose first line is exactly the answer still fail, e.g. `'d2ad5080357b40bb\nValue'` (pool 0,
   ordinary). Strict equality can only hold for a reply that ends with EOS before any newline, and none did.

Continued from the engine-era `exec_report.md` (12-04). All GPU phases ended earlier. exec_1 and exec_2 ran only the CPU analysis, in the foreground on the login node (about 10 s each, no model load, no GPU job).

## Milestones
- [x] code written: runner `/login2-data/leesangjun/SJ/actquant/search/tests/rloop/t19_gap.py` (new, 12-04),
  `code/lock.py` (12-04), `code/run_phase.sh` (engine wrapper, 12-04, retired), `code/finalize.py` + `code/finalize.sh` (12-07)
- [x] sanity test: A100 sanity rc 0 (`results/raw/sanity_summary.json`, `sanity_rows.jsonl`). It passed the zero-gap
  parity check (identical generated tokens, first gold-token logit within 0.001), the rotary and cache-slot checks and
  the parser fixtures, and its pool hashes match the engine smoke. Two earlier sanity runs (rc 1) were superseded.
  Analysis fixtures, run 12-07 before the real data: the LR interval gives win table (20,2)/128 → [7.6, 21.3], the
  mirrored loss → [-21.3, -7.6] and no discordant pairs → [-1.5, 1.5]. A known ranking gives ρ = 1.0. A constant
  ranking gives undefined, which maps to the engine value -2 so the `above` rank gates stay closed.
- [x] smoke through the production scorer: engine one-item job rc 0 (`results/jobs/20261204-131941_ea8c79_one_item.log`).
- [x] full run: calibration `E-0035-20261204-140559_{726047_t19_cal_0_1,a5d116_t19_cal_2_3,2e3ea2_t19_cal_4_5,8de4a8_t19_cal_6_7}`,
  lock (`results/raw/lock.json`, lock_sha256 `fed34aa8…`) and dense
  `E-0035-20261204-164629_{78bf79_t19_dense_0_1,e4b103_t19_dense_2_3,d566f3_t19_dense_4_5,054419_t19_dense_6_7}`.
  All rc 0. GPU use: 1.97 of 24 GPU-h.
- [x] done (exec_1, parsed scoring, superseded): code hash `d4f452325c80a76d219da468a0856d2292a9a4f0ec02b5747a08f5777dc2456c`, score `hold`.
- [x] done (exec_2, registered scoring): `bash code/finalize.sh` rc 0 (the first attempt crashed on an unset
  variable in outputs writing and was fixed before the run reported here) → `results/per_unit.jsonl` (2,316 lines:
  decision rows under `transfer` / `alloc0..7`, diagnostics under `parsed_diag` / `parsed_alloc0..7`),
  `results/metrics.json` (top level = registered scoring, `parsed_diag` = parsed scoring), `results/outputs.jsonl`
  (2,048 rows, now with `text_match`, `parsed_match`, `arm` (registered picks) and `parsed_diag_arm`),
  `results/finalize.done`, `results/finalize_stdout.json`. `verdict.json` written: `kill`, stdout in
  `results/score_stdout.json`. Code hash: `edab108f1b0aaddf6d315ee2f93449d8513799259568b76952404e16f87dabe3`.

Audit in finalize.py: none of these checks failed.
- Row counts are complete: cal 1,024 = 8 × 64 × 2, dense 1,024 = 8 × 128.
- Allocation hashes match the lock. The parsed-scoring picks recomputed from the raw rows equal lock.json (pools 3 and 5).
  The registered-scoring picks (both pool 3) differ from lock.json's skipped pick, because lock.json was built from the parsed scoring.
- Each query has one prompt hash across allocations and layouts.
- One environment across all workers: torch 2.5.1+cu121, transformers 4.51.3, A100-SXM4-80GB, bf16.
- Each allocation has the same KV config in its cal and dense workers.
- Geometry: ordinary 16,320 tok, rotary_last 16,319; skipped 16,320 tok, rotary_last 24,511; dense 24,512 tok, rotary_last 24,511. Cache slots equal the token counts.

## Facts carried from exec_report.md (parsed scoring)
- Calibration parsed-value match rates (pool order, 64 queries, seed 11997):
  - ordinary [0.891, 0.625, 1.0, 1.0, 0.844, 1.0, 1.0, 0.0]
  - skipped [0.813, 0.359, 0.594, 0.953, 0.781, 0.969, 0.938, 0.0]
- Picks in lock.json (parsed scoring, superseded for the decision):
  - ordinary `65e7c12c9bbb…` (pool 3), chosen from a four-way tie at 1.0 (pools 2, 3, 5, 6) broken by ascending hash
  - skipped `9eb24d6d3a59…` (pool 5)
- The engine restart orphaned the first dense submission (SLURM 1719154–1719157) before it started, so it was
  cancelled and resubmitted as 1719976–1719979.

## Calls
- 12-04 · engine executor: runner, sanity, calibration, lock, dense jobs · `search/tests/rloop/t19_gap.py` (new), `code/lock.py`, `code/run_phase.sh`
- 12-07 · exec_1: started report.md from the template, carrying exec_report.md. Wrote and ran finalize, ran score.py,
  and filled the breakdown · files: `report.md`, `code/finalize.py`, `code/finalize.sh`, `results/per_unit.jsonl`,
  `results/metrics.json`, `results/outputs.jsonl`, `results/finalize.done`, `results/score_stdout.json`,
  `verdict.json`. Nothing changed outside the experiment folder. No new GPU job.
- 12-07 · exec_2 (fix round after audit_1): finalize.py now scores the decision rows with `smoke_text_match`,
  recomputes both picks with the ascending-hash tie-break and keeps the parsed scoring as `parsed_diag`. Reran
  finalize.sh and score.py: hold → kill · files: `code/finalize.py`, `report.md`, `results/per_unit.jsonl`,
  `results/metrics.json`, `results/outputs.jsonl`, `results/finalize.done`, `results/finalize_stdout.json` (new),
  `results/score_stdout.json`, `verdict.json`. Nothing changed outside the experiment folder. No GPU job.

## Breakdown and outputs

### A. Registered scoring (decision)

score.py per-level table for pick_gain_pp: every level is 0.00 with bootstrap [0, 0]: half even / odd (n 64 each) and
q000–031 / 032–063 / 064–095 / 096–127 (n 32 each). Paired table: 128 both wrong, 0 discordant, LR statistic at 0 = 0.
The cal (ordinary and skipped) and dense rates are 0.000 for all 8 allocations, and so is every half and block
level. All 2,000 bootstrap replicates have a constant ranking (ρ undefined).

**Reply types under the registered scoring (counts; "contains answer" = not equal but the answer string is in the reply):**

| pool | dense: contains answer | dense: malformed | dense: other | cal ord: contains / malformed / other | cal skip: contains / malformed / other |
|---|---|---|---|---|---|
| 0 | 119 | 8 | 1 other value | 57 / 7 / 0 | 52 / 12 / 0 |
| 1 | 98 | 30 | 0 | 40 / 24 / 0 | 23 / 41 / 0 |
| 2 | 93 | 35 | 0 | 64 / 0 / 0 | 38 / 26 / 0 |
| 3 | 119 | 9 | 0 | 64 / 0 / 0 | 61 / 3 / 0 |
| 4 | 85 | 25 | 18 suffix err | 54 / 1 / 9 | 50 / 1 / 13 |
| 5 | 120 | 8 | 0 | 64 / 0 / 0 | 62 / 2 / 0 |
| 6 | 103 | 25 | 0 | 64 / 0 / 0 | 60 / 4 / 0 |
| 7 | 0 | 127 | 1 suffix err | 0 / 63 / 1 | 0 / 62 / 2 |

- Strict match is 0 in every cell. Reply openings: "The value for …" in 1,517 of 2,048 rows; reasoning preamble or
  other in 516; bare value first in 15 (pool 0: 13, pools 3 and 5: 1 each). Each bare-value reply carries trailing
  text after the newline ("…\nValue", "…\n\nValue").
- Example, registered pick pool 3 (both arms), q 12097/1: "The value for r12097-1-0 is 7fbef580f36a7954. \n\nTo"
  (32 tok, first gold logit 16.63, boundary gold 32.75, tf -0.00). Scored wrong, although the value is right.
- Example, pool 3, q 12097/0: "Okay, let's see. The user provided a bunch of records …" (64 tok, cut off, first gold
  logit 14.19, tf -9.88). Scored wrong, and holds no value.
- There is no win or loss example: both arms are the same allocation, so all 128 pairs are identical.

### B. Parsed-value diagnostic (group parsed_diag; not read by any predictions row)

Everything below is the exec_1 analysis. It credits the value parsed from noncompliant replies.

**Paired table, dense, skipped pick (pool 5) vs ordinary pick (pool 3), 128 queries:**

| | count |
|---|---|
| both right | 113 |
| skipped right, ordinary wrong | 7 (q 0, 39, 41, 44, 65, 71, 73) |
| skipped wrong, ordinary right | 6 (q 50, 53, 57, 72, 75, 91) |
| both wrong | 2 |

LR statistic at zero gain: 0.077.

**Per allocation (exact-match rate):**

| pool | cal ordinary | cal skipped | dense (128) | dense even | dense odd | dense q0–31 | q32–63 | q64–95 | q96–127 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.891 | 0.813 | 0.930 | 0.922 | 0.938 | 0.875 | 0.875 | 0.969 | 1.000 |
| 1 | 0.625 | 0.359 | 0.766 | 0.813 | 0.719 | 0.844 | 0.750 | 0.656 | 0.812 |
| 2 | 1.000 | 0.594 | 0.727 | 0.828 | 0.625 | 0.750 | 0.688 | 0.500 | 0.969 |
| 3 (ord pick) | 1.000 | 0.953 | 0.930 | 0.969 | 0.891 | 0.938 | 0.906 | 0.875 | 1.000 |
| 4 | 0.844 | 0.781 | 0.664 | 0.750 | 0.578 | 0.562 | 0.719 | 0.719 | 0.656 |
| 5 (skip pick) | 1.000 | 0.969 | **0.938** (best) | 0.969 | 0.906 | 0.969 | 0.906 | 0.875 | 1.000 |
| 6 | 1.000 | 0.938 | 0.805 | 0.875 | 0.734 | 0.875 | 0.750 | 0.594 | 1.000 |
| 7 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

- Dense ranks top 5 > {0, 3} tied > 6 > 1 > 2 > 4 > 7. The skipped pick has the highest dense rate. The ordinary pick
  ties for second, 0.78 pp lower.
- Ordinary calibration tied pools 2, 3, 5 and 6 at 1.0. Their dense rates are 0.727, 0.930, 0.938 and 0.805. Under
  the tie-break the ordinary pick was 3, and it would have been 2 under a different tie order.

**Query-position breakdown of pick_gain_pp (score.py per-level table):**

| level | n | gain pp | bootstrap 95% |
|---|---|---|---|
| half even | 64 | 0.00 | [-6.25, 6.25] |
| half odd | 64 | +1.56 | [-7.81, 10.94] |
| q000–031 | 32 | +3.13 | [0.00, 9.38] |
| q032–063 | 32 | 0.00 | [-15.6, 15.6] |
| q064–095 | 32 | 0.00 | [-15.6, 15.6] |
| q096–127 | 32 | 0.00 | [0.00, 0.00] |

The aggregate rows (lcb, ucb, ρ, same_pick) are single units and have no per-level values in score.py. Rank
statistics by half, computed in finalize:

| | even | odd |
|---|---|---|
| ρ skipped | 0.898 | 0.762 |
| ρ ordinary | 0.791 | 0.545 |
| ρ gain | +0.107 | +0.217 |

- Dense split-half ρ (even vs odd) = 0.898.
- The rank gain is above the 0.20 gate on the full set (0.218) and in the odd half. It is below the gate in the even
  half.
- The bootstrap interval for ρ gain includes 0: [-0.034, 0.348].
- No bootstrap replicate had an undefined (constant) ranking.

**Failure types in dense outputs (128 per allocation):**

| pool | correct | malformed: reasoning preamble cut off at 64 tokens | malformed: reasoning preamble, stopped early | malformed: other | prefix-preserving suffix error | other value | wrong record |
|---|---|---|---|---|---|---|---|
| 0 | 119 | 8 | 0 | 0 | 0 | 1 | 0 |
| 1 | 98 | 30 | 0 | 0 | 0 | 0 | 0 |
| 2 | 93 | 25 | 10 | 0 | 0 | 0 | 0 |
| 3 | 119 | 6 | 2 | 1 | 0 | 0 | 0 |
| 4 | 85 | 18 | 5 | 2 | 18 | 0 | 0 |
| 5 | 120 | 4 | 4 | 0 | 0 | 0 | 0 |
| 6 | 103 | 7 | 18 | 0 | 0 | 0 | 0 |
| 7 | 0 | 125 | 2 | 0 | 1 | 0 | 0 |

- "Reasoning preamble" means the reply begins "Okay, let me / let's see…" and holds no 16-hex value within the
  64-token reserve. "Stopped early" means the newline stop fired before any value appeared.
- "Malformed: other" covers replies such as "Value for r12097-39-1?" (the model echoed a question).
- Dense has 0 wrong-record copies in all 1,024 rows. Calibration has 1, in pool 7, skipped layout.
- Almost all errors in pools 0–3 and 5–6 are reasoning preambles that never reach a value. Only pool 4 has
  prefix-preserving copy errors: 18 dense, 8 cal ordinary and 12 cal skipped. Examples, with the answer second:
  `9a8a2e60f7d8528` vs `9a8a24afe0fd8528`; `55297fdf511cd1d6` vs `55297fdf51ecd1d6`.
- Correct replies almost all start "The value for …". The exceptions are 3 bare-value replies in pool 0.

Calibration failure types are in `results/metrics.json` → `labels`. Errors move between layouts as follows:

| pool | layout | malformed | correct |
|---|---|---|---|
| 2 | ordinary | 0 | 64 |
| 2 | skipped | 26 | 38 |
| 1 | ordinary | 24 | – |
| 1 | skipped | 41 | – |

- Pool 7 fails everywhere: 63 cal ordinary and 62 cal skipped replies are malformed.

**Signals (dense means by allocation and label):**

| pool | label | first gold-token logit at the prompt end | gold logit at the answer boundary | teacher-forced gold log-prob | tokens generated |
|---|---|---|---|---|---|
| 5 | correct | 18.25 | 31.5 | – | 35.5 |
| 5 | malformed | 16.83 | – | – | 61.8 |
| 3 | correct | 17.14 | – | – | 48.5 |
| 3 | malformed | 15.51 | – | – | 57.8 |
| 7 | all | 13.6 | – | -10.6 | – |
| 4 | prefix-suffix error | – | 34.8 | -7.78 | – |
| 4 | correct | – | 34.8 | -0.05 | – |

- In every pool the first gold-token logit at the prompt end is about 1–2 points higher on correct rows than on
  malformed rows.
- Pool 4's suffix errors have the same boundary gold logit as its correct rows (34.8). Their teacher-forced gold
  log-prob is -7.78, against -0.05 for correct rows. So these errors arise after the correct first token, during copying.
- Margin (gold minus the top competitor logit) was not recorded by the runner (`margin: null` in outputs.jsonl).
- Data quirk: mean teacher-forced gold log-prob on *correct* rows is far from 0 in several pools (pool 5 -5.07,
  pool 6 -7.27). Single rows such as q0/pool 5 show tf = -0.00. The cause is not established. The registered
  `tf_gold_logprob` field may not be comparable across rows, so it is reported as recorded and not used in any row.

**Examples (dense, skipped pick pool 5 vs ordinary pick pool 3):**
- Skipped wins, q 12097/0:
  - pool 5, correct, 34 tok, first gold logit 14.12, boundary gold 35.00, tf -0.00: "The value for `r12097-0-0` is
    `45b485940ae811cd`."
  - pool 3, malformed, 64 tok, first gold 14.19, tf -9.88: "Okay, let's see. The user provided a bunch of records
    with keys like r12097-0-0, r12097-0-1, and so on, …" (cut off).
- Skipped wins, q 12097/39:
  - pool 5, correct, 35 tok, first gold 15.38, boundary 34.00: "The value for r12097-39-0 is 52946377f5f4b331."
  - pool 3, malformed, 15 tok, first gold 16.88: "Value for r12097-39-1?" (echoes a question about a different key).
- Skipped loses, q 12097/50:
  - pool 5, malformed, 64 tok, first gold 16.50, tf -7.67: "Okay, let's see. The user provided a list of records,
    each with a key like r12097-50-0 to r12097-50-819, …" (cut off).
  - pool 3, correct, first gold 17.88, boundary 34.00: "The value for r12097-50-0 is 0b0f414fd7dfe455. This is a
    hexadecimal number, …"
- Skipped loses, q 12097/53:
  - pool 5, malformed, 60 tok, first gold 21.88: "Okay, let's see. … They're asking for the value of
    r12097-53-0.\n\nLooking" (stopped before the value).
  - pool 3, correct, boundary gold 37.75.

All 13 discordant pairs between the two picks are a correct "The value for …" reply against a malformed reply in
reasoning-preamble or question-echo form. None is a wrong-record copy and none is a suffix copy error.

## Deviations from the prereg
- **Parser (corrected in exec_2).** The registered exact match is the whole stripped reply == answer. The runner
  (`t19_gap.py`) computed a parsed match instead: the first run of ≥6 lowercase hex chars, after deleting record
  keys, equals the answer. It used that for the calibration lock (lock.json) and exec_1 used it for every decision row,
  so the scored result was `hold`. audit_1 flagged this as blocking. The decision rows now use the registered
  `smoke_text_match`, and both picks are recomputed from it. Result `kill`. The parsed scoring survives only as the
  `parsed_diag` diagnostic. The dense phase still ran under the parsed lock, but that does not matter: all eight
  allocations were scored on all 128 dense queries. lock.json was not rewritten.
- **Registered metric is degenerate on these outputs.** Under the registered scoring and stop rule, exact match is
  0 everywhere (see Score). The ranking statistics are therefore undefined, and same_pick = 1 comes from the hash
  tie-break, not from calibration. This is a fact about the registered metric, not a change to it.
- **Answer-boundary gold logit.** It is read at the decode step that emits the parsed value's first character (step
  0 when nothing parses). The teacher-forced gold log-prob follows the model's own prefix up to that step. No
  win / kill row uses these signals.
- **Two-phase execution** (calibration → CPU lock → dense), so the picks were locked before dense items were generated.
- **Dense jobs resubmitted** after the engine restart (see above). lock.json is unchanged.
- **Rank intervals.** Calibration queries were resampled jointly for both layouts and dense queries on their own:
  2,000 reps, seed 0, percentile.
- **Aggregate rows.** lcb, ucb, ρ and same_pick are emitted once each as unit `aggregate`, as the prereg's Metrics
  section specifies. The extra rows `dense_em` (group alloc0..7, per query) and `rho_ordinary` are informational
  and not used by any decision row.

## Problems / what a fix round needs
- None blocking for scoring. The registered exact match cannot be met by any reply that stops on the newline rule
  (see Score), so the kill comes from ties at zero. Whether this pilot tests C-0122 at all is a PI decision. The runner did not record a logit margin, so it is missing.
- Teacher-forced gold log-prob on correct rows is inconsistent (see Signals). Anyone who relies on it should first
  check the tokenization of gold_ids against the generated value tokens.

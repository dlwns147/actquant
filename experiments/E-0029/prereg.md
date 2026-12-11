# Preregistration — E-T15b: Archive census of lookup splices and early-correct cap hits

**In plain words:** Using only stored E-0022 outputs (no GPU), we count failed lookup answers that start with the target record's marker and end with another record's unique text, and wrong answers that hit the response cap although an earlier boundary already scored correct. The counts settle two bookkeeping questions about what the failures look like. They do not identify any internal mechanism.

- Type: diagnostic
- Target claims: C-0110, C-0111
- Code change: small (new CPU script under `tests/rloop/`; frozen task parsers reused)
- Depends on: none
- Size: all eligible archived units, as a census over the forty E-0022 draw files and the panel manifest. A single verified case settles an existence claim, and a zero is bounded to eligible rows only.
- Inputs (paths from the project record, not verified here): `/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/results/panel/panel_items.jsonl`, the draw files under `/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/results/p1`, `/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/audit.json`, `search/tests/rloop/e0013_score2.py`, `search/utils/helmet.py`.
- Start from: the existing E-0022 prompt-aligned recount script and `e0013_score2.py` for scorer replay, if present; otherwise new.
- One-item command: none
- Expected fields: per json_kv failure `target_marker_found`, `foreign_suffix_record_id` or null, `tokenization_verified`; per cap hit `boundary` in {first newline, first sentence end, first 32 tokens}, `correct_at_boundary`, `scorer_replay_matches`, plus the scorer's monotonicity result
- Question: How many eligible failures are identifiable wrong-record splices, and how many cap hits were already correct at a frozen earlier boundary?

```predictions
- claim: C-0110
  metric: verified_splice_count
  group: draws
  direction: above
  threshold: 0
  why: "Any token-hash-verified splice shows an output that matches parts of two source records."
- claim: C-0111
  metric: verified_early_correct_count
  group: draws
  direction: above
  threshold: 0
  why: "Any verified case shows a correct answer earlier in an output that then hit the cap."
```

## Hypotheses under test & predictions
| Claim | If true | If false |
|---|---|---|
| C-0110 splices exist | at least one verified splice, share reported per budget | zero among eligible rows |
| C-0111 early-correct cap hits exist | at least one cap hit scores correct at an earlier boundary after full-output replay | zero, or the scorer is monotone and cannot expose the event |

## Design
- **Manipulated variable:** none (archive census).
- **Controlled variables:** the frozen parsers; boundaries fixed before outputs are read; the target marker is the gold value's first 8 characters (the C-0106 definition) and must be unique among visible records; the terminal suffix is at least 8 characters and unique to a different visible record; prompts are reconstructed with the original tokenizer path and the token hash verified, and ambiguous, truncated and unreconstructable rows are reported separately. The cap-hit cohort is built from row cap flags and scores, and the genuine-stop-token check is applied on the final step.
- **Strongest simple baseline:** the knapsack rows of the same items, counted identically.
- **Known-answer test:** insert 5 synthetic splices and 5 synthetic early-correct cap hits into a copy of the files. All 10 must be detected and none of 5 clean controls.

## Metrics
- **Primary:** verified splice count and share per budget; verified early-correct count and eligible denominator per budget and task.
- **Secondary:** counts of ambiguous, truncated and unreconstructable rows; whether the scorer's postprocessor can turn a zero into a one under shortening (if not, record that this scorer cannot expose the event).

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| splices ≥ 1 | Identifiable wrong-source splices exist | C-0110 resolved with counts | A |
| splices = 0 | None among eligible rows | C-0110 closed, bounded to eligible rows | A |
| early correct ≥ 1 | Some cap hits had already answered | C-0111 resolved with share | A |
| early correct = 0 or scorer monotone | None, or not detectable | C-0111 closed | A |
| known-answer test fails | Parser invalid | none | D |

## Budget
- Max GPU-hours: 0 (CPU partition `cpu-max10`, QOS `nogpu`).
- Max wall-clock: 6 h.

## Pseudocode
```
for row in E0022 json_kv failures: verify token hash; marker=gold[:8]; suf=unique other-record suffix >=8 chars
for row in cap-hit rows: replay scorer on full output; for b in frozen boundaries: correct_at_b = scorer(out[:b])
report counts, shares and denominators per budget and task; knapsack rows counted the same way
```

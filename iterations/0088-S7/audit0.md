E-0029, the census of archived lookup failures and response-cap hits, needs a targeted correction before its splice counts are accepted. The reported 126 splices reproduce from the saved rows, but the parser excludes at least one valid case because the same source record appears twice in the prompt. [OBS:experiment/results/splice_rows.jsonl] [INFER] The separate response-cap result reconciles with the archive. None of the 3,162 eligible wrong answers from the random draws or the 16 from the knapsack baseline scored correct at a preregistered earlier boundary. [OBS:experiment/results/census_summary.json]

### Blocking finding

**The splice parser counts occurrences of text instead of distinct source records.** The preregistration requires a suffix unique to a different visible record. The parser gives a context record and its demonstration copy separate IDs, then rejects any suffix with multiple occurrences before checking which records contain them. In the first saved splice row, the suffix `-61009e6770e3` appears in a context record and in a demonstration with the identical key and value. The output starts with the target marker, and the row passed token verification, but the parser marked it ambiguous. That exclusion changes the numerator and eligible denominator at 5.155 GiB for C-0110, the wrong-record splice existence claim. Resolve matches to distinct key-value records before testing uniqueness, add a regression case with a repeated context record, and regenerate the counts, shares, and figure from the existing archive. [OBS:experiment/prereg.md:39] [OBS:experiment/code/e0029_census.py:71] [OBS:experiment/code/e0029_census.py:125] [OBS:experiment/results/splice_rows.jsonl:1] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/results/panel/panel_items.jsonl:1] [INFER]

### Checks and nonblocking findings

- The single census covered 40 random-draw files and two knapsack files with 600 rows each. The row recount reproduced 83 of 1,202 and 43 of 349 splices at 5.155 and 5.762 GiB, respectively, under the implemented rule. The same code counted both arms. [OBS:experiment/results/splice_rows.jsonl] [OBS:experiment/results/per_unit.jsonl]
- For C-0111, the early-correct response-cap claim, all 3,185 full-output scorer replays matched the archived scores. Seven rows ended on configured stop tokens at the cap and were excluded. The known-answer job detected all five planted splices and all five planted early-correct cap hits, with zero detections across five clean controls. Both jobs have engine records and matching logs in the source experiment directory. [OBS:experiment/results/census_summary.json] [OBS:experiment/results/sanity/sanity_result.json] [OBS:experiment/results/jobs.jsonl] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0029/results/jobs/]
- The figure uses zero-based counts and reproduces the saved summary. Its metadata and the report call the budgets “bits,” although they are memory caps in gibibytes (GiB). The sanity job’s adopted record also charges 0.26 GPU-hours despite the CPU submission requesting no GPU. The executor disclosed the new external census script, and its bundled copy matches the hash recorded by the run. [OBS:experiment/code/make_figures.py] [OBS:experiment/results/figures.yaml] [OBS:experiment/exec_report.md] [OBS:experiment/results/jobs.jsonl] [OBS:experiment/results/census_summary.json] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/prereg.md:3]

```verdict
pass: false
redesign: false
redesign_reason: ""
blocking:
  - "The splice parser counts repeated appearances of one key-value record as multiple source records at experiment/code/e0029_census.py:71 and :125. A token-verified 5.155 GiB draw in experiment/results/splice_rows.jsonl:1 is excluded even though its suffix appears in the same key-value record in the context and a demonstration. Deduplicate matches by record identity, add a repeated-record regression case, and recompute the verified splice count and eligible share."
nonblocking:
  - "The sanity job record charges 0.26 GPU-hours even though the submitted CPU job requested no GPU and its log confirms that the known-answer test passed."
  - "The execution report and figure metadata label the 5.155 and 5.762 memory caps as bits. Use GiB in both places so readers can identify the budgets correctly."
  - "The generated proof-of-concept page shows stale predictions and an unrelated diagram. Refresh it from the locked preregistration and audited results."
prereg_deviations:
  - "The splice implementation requires a single prompt occurrence where the preregistration requires a unique visible source record. The distinction changes the splice census."
```
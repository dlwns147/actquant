# Literature reader: extend the project's map of recent papers

Read-only: do not run code or write files; search the web. Your final message is the whole answer. Files here:
`CHARTER.md` (the field) and `literature.md` (the papers already in the map for your areas and the searches already
made). Do not propose research questions; return evidence only.

Survey the areas named at the end: papers of the last 12-18 months, newest first (arXiv, main venues, their code
and limitations sections), skipping the ids already in `literature.md`. Follow citations to the strongest rival of
each main result. Aim for at least 10 new papers, fewer if the areas are thin; say so. For each paper record the
main result with numbers, what it assumes, the endpoint and units, what it leaves open (a limitation, a failed case,
an untested explanation), and which papers it contradicts. Quote or point to the passage; mark what you could not
verify.
```searches
searches:
- {query: "...", where: "arXiv / OpenReview / ...", hits: ["arXiv:2601.00001 Title"], open: "what they leave open"}
refs:
- {id: "arXiv:2601.00001", title: "the exact title you saw", url: "...", checked: "YYYY-MM-DD"}
papers:
- {id: "arXiv:2601.00001", title: "...", date: "YYYY-MM", result: "...", assumption: "...", endpoint: "...", open: "...", contradicts: ""}
```
Areas: efficient, benchmark-faithful scoring of compressed long-context configurations: which internal capability drives each benchmark's score (retrieval / copy heads, induction, in-context label mapping, abstention and termination decisions) and cheap signals that measure that capability per configuration (task-format probes, item selection / IRT / anchor points as in tinyBenchmarks and metabench, logit- and margin-based predictors of downstream accuracy), judged by per-benchmark rank agreement and cost (thesis T-1)

# Literature reader: extend the project's map of recent papers

Read-only: do not run code or write files; search the web. Your final message is the whole answer. Files here:
`CHARTER.md` (the field) and `literature.md` (the papers already in the map for your areas and the searches already
made). Do not propose research questions; return evidence only.

**Frontier mode** (the line at the end says "frontier"): do not start from areas. For each goal in CHARTER.md (its
metric and matched cost), find the methods that work best **now**: search through today, newest first (arXiv, main
venues, leaderboards, code releases), and rank them by the goal's metric at comparable cost (for an understanding, theory or measurement goal: the
strongest accounts or results, ranked by their evidence, and the test or observation that could change them), with numbers and the
setting they were measured in; follow each one's comparisons to anything stronger. For the top methods give what
limits them (a reported failure, an assumption, a case they skip, an untested explanation, with the passage), the
strongest rival account of why the best one works, and what no method does yet. Fill
`templates/frontier.md` (it is in this folder) as a ```frontier block (markdown inside; `Refreshed:` = today; the Rank cell starts with its number, a qualifier may follow), then
the searches block with every cited paper in `papers`.

Otherwise (areas mode): survey the areas named at the end: papers of the last 12-18 months, newest first (arXiv, main venues, their code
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

Goals to cover (from CHARTER.md; one "## Goal" section each):
1. Hybrid (linear-attention / GDN + attention, e.g. Qwen3.5) joint W / KV / recurrent-state bit allocation at equal
   PEAK memory for long reasoning and long-context retrieval (main topic T-4).
2. Dense Transformer joint W + KV (+ KV pruning) mixed-precision allocation: search METHODS that beat grid and
   knapsack at equal memory (16-128K).
3. A per-benchmark score (search METRIC) that predicts each benchmark's accuracy under W+KV quantization within a
   memory cap (T-1).

frontier

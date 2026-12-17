# Literature reader: extend the project's map of recent papers

Read-only: do not run code or write files; search the web. Your final message is the whole answer. Files here:
`CHARTER.md` (the field), and by mode: areas mode `literature.md` (the papers already in the map for your areas and the
searches already made); frontier mode `process/frontier.md` when present and `templates/frontier.md`; and
`directives.md` when present (the user's rules for your role: follow them). Do not propose
research questions; return evidence only.
Use the paper ids and dated queries already in the map to skip known work; for each contender open its method,
comparison table, setup and limitations passages (not the whole paper) and follow stronger rivals it cites; record
the passage location and setting as you go. Stop on a contender once its decisive passage is read.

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

Areas (12-17, user asked "생성 길이 문제는 어케 해결할수 잇는데? 관련 연구는 뭐지?"):
1. Error accumulation of KV-cache / recurrent-state quantization over LONG generation in reasoning models (long CoT,
   thousands of tokens): papers reporting that quantized / compressed models generate longer, fail to terminate or hit
   the length cap (e.g. quantized reasoning model studies, PM-KVQ, R-KV and rivals); what they do about it
   (progressive / position-dependent precision, re-quantization schedules, residual full-precision windows, length-aware
   calibration or proxies) and with what numbers.
2. Quantization of linear-attention / SSM / gated-delta-rule recurrent STATE (Mamba / Mamba2 / GDN / hybrid models):
   state quantizers, mixed precision per head / layer, how they calibrate, error growth with length.
3. Interaction between KV quantization and state quantization (or between quantization noise sources) in hybrid models;
   joint allocation under one memory budget; calibration proxies that predict long-generation accuracy.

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

Your areas: sub-4-bit recurrent-state quantization (1, 2 and 3 bits per value, or mixed with an average below 4) in linear-attention / SSM / Gated-DeltaNet / Mamba / RWKV / hybrid models: which papers go below 4 bits, which fixes make it work (error feedback, stochastic rounding, low-rank or sparse residuals, rotation / Hadamard, vector or codebook quantization, decay- or lifetime-aware precision, periodic refresh to higher precision, outlier channels), what breaks first (long decode horizon, reasoning length, retrieval), and state-compression alternatives at equal bytes (low-rank state, state pruning, head dropping)
Also report, as a table at the end: for each paper, the lowest state bit width it reports, the model, the endpoint and the loss vs full precision at that width.

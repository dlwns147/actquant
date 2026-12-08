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

Areas: hybrid and linear-attention / SSM models (Gated DeltaNet, Mamba-2, Qwen3.5, Qwen3-Next, Nemotron-H, Jamba, Falcon-H1, Kimi-Linear): post-training quantization of weights, KV cache of the attention layers, and recurrent state; mixed-precision bit allocation across these

## Extra task: baselines for hybrid models
The project needs the BASELINES for hybrid-model W / KV / state quantization at matched memory (grid and knapsack are
NOT used as baselines for hybrid models). After the map rows, add a fenced block ```baselines``` listing the strongest
published methods a new hybrid allocation method must beat, best first. For each: id, title, what it quantizes
(weights / attention KV / recurrent state / activations; bits), whether it allocates bits (mixed precision) or is
uniform, models and sizes evaluated (is a Qwen3.5 / Gated DeltaNet hybrid among them?), benchmarks and long-context
lengths, headline number vs its own strongest rival, official code (URL, license, framework) and how hard it would
be to run on Qwen3.5-2B / 4B with transformers 5 (a note), and its known failure cases. Then 3-6 lines: which 2-3
methods together form the strongest fair comparator set at matched memory, and why. Mark anything unverified.

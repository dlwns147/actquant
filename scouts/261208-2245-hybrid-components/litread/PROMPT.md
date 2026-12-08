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

Areas: quantization of hybrid / linear-attention / SSM language models (Gated DeltaNet, Mamba-2, Qwen3.5, Qwen3-Next, Nemotron-H, Jamba, Falcon-H1, Kimi-Linear, MiniMax): weight quantizers, KV-cache quantizers for the attention layers, recurrent / conv state quantizers, and the calibration or optimization each uses

## Extra task: which quantizer for which component (decides our hybrid stack)
We must choose, for a Gated-DeltaNet hybrid (Qwen3.5-2B / 4B, transformers 5, RTX PRO 6000 Blackwell), the quantizer and
its optimization for each memory component, following what the newest work (2025-2026, newest first) actually uses.
After the map rows add a fenced block ```components``` with one section per component:
- weights (linear layers of both the attention and the linear-attention / SSM blocks; also in_proj / gates / conv),
- KV cache of the full-attention layers (long context, 2-4 bit),
- recurrent state (DeltaNet / SSM state matrix) and the short-conv state.
For each component list the methods recent hybrid / SSM papers use or recommend (e.g. RTN / GPTQ / AWQ / QuaRot-style
rotation / Hadamard / SmoothQuant-style smoothing / KIVI-style per-channel K + per-token V / learned scales / outlier
handling / mixed precision / dual-axis state quantizers), with: bits and granularity (group size, per-channel / token /
head), the calibration or optimization step, reported accuracy vs FP16 on which hybrid model and benchmark, what fails
for hybrids specifically (e.g. methods built for Transformers that break on SSM blocks, state outliers, error growth
over the recurrence), and official code. End each section with the de-facto standard today and the strongest method,
with the paper ids. Then 3-6 lines: the recommended per-component stack for a fair, current hybrid baseline, and which
choices are still open in the literature. Mark anything unverified.

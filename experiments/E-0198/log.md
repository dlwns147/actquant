# E-0198 (lab investigation)
- Question: At a fixed memory, can the damage of storing a KV block at a lower width be predicted without accuracy as (its rounding error) x (how strongly later tokens read it) x (how long it stays at that width), well enough to order static and lowered-when-full KV plans, and to derive which block to lower and when?
- Goal line: at a FIXED runtime memory, as the token count grows during generation, shrink the recurrent state and the KV cache dynamically and optimally
- Budget: 12 GPU-h
- Opened: 2026-12-26 18:41

## Notebook
- 2026-12-26 18:41 Plan frozen, prior k1 taken from new-question k4 (GO / GO; what is published is in plan.md). Specs built: 109 of the 128 texts (19 maths, 90 puzzles; the others have under 16 blocks or a prompt too long for the static windows). Step 1 uses the deployed driver of E-0197 unchanged; no accuracy is measured. Note: plain adding over time predicts AL far ahead of PF, accuracy says level: this step can refute the user-facing hypothesis as I told it.

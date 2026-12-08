# context/ — raw material from the PI (the shared fact layer)

Both agents receive this directory **identically**; each interprets it independently.

| Path | What to put there | Importance |
|---|---|---|
| `failures.md` | Methods you tried that failed, how they failed, what you thought the reason was | very high |
| `anomalies.md` | Results that came out differently than expected; phenomena you do not understand | very high |
| `logs/` | Training logs, ablation CSVs, wandb exports, ... (summaries for large files) | very high |
| `papers/` | Key papers as PDFs or `<arXiv id>.md` notes | high |
| `code_pointers.md` | Paths of the key implementation files; where each equation is implemented | high |

- Do not put agent-generated results here (they accumulate in `experiments/` and `knowledge/`).
- This directory is copied for every agent call, so keep large files as summaries and the originals in a `.gitignore`d path.

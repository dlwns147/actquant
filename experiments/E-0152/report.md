# E-0152 report
status: done (p2)
score: Eq. 8 2K late sign accuracy 5/11 (CI 0.17-0.77), 4K 7/11 (0.31-0.89); decision rule (CI lower bound > 0.5 on late) not met -> "not shown". 14/24 exchanges tie within 2 paired SE (test cannot separate models well).

## p1
Base plan, 24 equal-byte exchanges, frozen forecasts (d8072831), replay code (b847a05a).

## p2 (2026-12-18)
- Text: WikiText-2 train parquet read directly (docs at tokens 1,115,000 and 1,277,384, 16,384 tokens; no overlap with E-0144 starts (>=20K) or E-0138 wt2 windows). mkdocs152.py now reads parquet via WT2JSON (system python pyarrow -> json), since the venv lacks datasets/pandas/pyarrow.
- Smoke (1 doc, 512 tokens): ref vs ref JSD 0 (max 0.0), no NaN, probabilities sum to 1. Full run ~3.5-5.5 min per plan for 2 docs x 14,336 tokens (27 runs, ~2.3 GPU-h on GPUs 3-7) -> stop rule not triggered; all 24 exchanges measured.
- Queue bug: first queue152.sh version mis-handled a busy GPU (`$?` after `!`); fixed and relaunched, no run duplicated or lost.
- Results, answer-first write-up: results/probes/p2.md; numbers: results/scores.json. Raw outputs outside the project in /SSD/actquant_rloop/E-0152/{out,jsd,logs}.
- Open: growth as the missing Eq. 8 term is neither supported nor excluded (only 2 growth-head exchanges, 1 decisive).

# E-0168: do growth-bounded or whole-plan-replay state allocations beat the Eq. 8 DP and the GGA+PW rule at 7 MB?

status: failed
reason: p1 call checked inputs only (all present on gs15/repo, GPUs 0-7 free); the codec build, plans, locks and scoring were not started. See results/probes/p1.md for the ordered next steps.

## Calls
- 2026-12-19 p1: read-only input check on login node and gs15; wrote results/probes/p1.md and this status line. No GPU, no jobs, no other files changed.

## p3
status: probed (plans, controls, manifests, forecasts locked; no verdict item scored, no accuracy read). Details: `results/probes/p3.md`; lock: `results/lock/LOCK.sha256.json`.
- A1 (growth-bounded DP, 23 of 24 traces): 14 heads differ from DB7, five width-2 heads lifted; differs from its sham. B1: one exchange won in round 1, no winner in round 2; B1 = DB7 + 2 heads. Forecast orders frozen (Eq. 8, A1 feasibility, B1 replay).
- Teacher: original bf16 Qwen3.5-4B (no KV/state quantization); self-distance 0, W4+fp32+K3 cell 0.0132, DB7 0.0202.
- Deviations: trace 0 missing, B1 prefixes WikiText, 2 B1 rounds. About 3.7 GPU-h. GPUs 2-7 released.
- Calls: 2026-12-19 p3: built drift/A1/sham/B1/lock; files: code/{drift168,a1_168,mkstreams168,mkwt168,mkman168,p3_*,lock168,analysis168,p1_mod,gs}.*, results/lock/, results/data/, results/probes/p3.md.

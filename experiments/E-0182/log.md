# E-0182 (lab investigation)
- Question: Under the deployed quad codec, which benchmark-free width cost orders equal-byte width swaps around HX1017 by measured missing-exit and required-structure loss on fresh non-benchmark prompts; and is a gradient-free noise-gain cost competitive?
- Goal line: G-80: our per-head state width cost model beats published state methods at equal measured memory (benchmark-free cost, accuracy only as verdict)
- Budget: 14 GPU-h
- Opened: 2026-12-21 04:16

## Notebook
- 2026-12-21 04:16 review v1 started on plan.md (Codex astra low)
- 2026-12-21 04:17 review v1 answered: 1 taken: replay/cost inputs restricted to non-benchmark captures (DeepScaleR / E-0178 split traces) with a provenance-checked frozen manifest (source dataset, ids, sha) before any cost is computed; Zebra capture excluded. 2 taken: resolution by item-paired bootstrap 95% CI excluding 0, discordant counts reported, else unresolved; no 2 pp rule. 3 taken: report diagonal energy sum AND squared sum of propagated signed residuals; rank both; their disagreement is a finding. 4 taken: reconcile 6,998,368 vs 6,997,760 with the engine's own ledger; all six plans must have identical deployed ledger totals. 5 taken: separate exit and structure rankings frozen; conflict rule: a cost qualifies for the next DP test only if it orders the resolved pairs of BOTH outcomes at least as well as the best rival and is not reversed on the combined arm; no superiority claim vs published methods from this step. 6 taken: escalation bounded inside 14 GPU-h: +200 fresh items x 1 seed on the 3 plans with unresolved pairs (~4 GPU-h); still unresolved -> stop and report.

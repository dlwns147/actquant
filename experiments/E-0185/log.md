# E-0185 (lab investigation)
- Question: Root cause, head level: is the behavioural damage of a quad state write carried by the component of the write residual that future queries read (read-visible) rather than its size, for exit and answer format, under HX1017+quad; and what explains all-layer restore < restore of layers 11,12,14 (2x2 with first-divergence token/error swaps)?
- Goal line: Build our own theory-grounded per-head state width cost model that beats published state methods at equal measured memory
- Budget: 16 GPU-h
- Opened: 2026-12-21 17:41

## Notebook
- 2026-12-21 17:41 ideas i1 started, blind, input only: decision=Claude Opus, design=Claude Fable, outside=Codex astra -> experiments/E-0185/ideas/i1/<angle>/answer.md; note what you take, set aside and why
- 2026-12-21 17:42 Plan written (plan.md): Exp0 runtime facts, Exp1 equal-energy read-visible vs orthogonal vs random residual removal, Exp2 2x2 all<subset with first-divergence swaps, Exp3 solution only after Exp1. Review 1221-1545 D2 chosen; user steer: root cause, no heuristic layer lists.
- 2026-12-21 17:43 review v1 started on plan.md (Codex astra low)

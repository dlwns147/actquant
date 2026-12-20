# E-0179 (lab investigation)
- Question: Does a benchmark-free termination-hazard width cost (grad of log(1-p_close) x actual quad/PW state error, plus loop-copy mass) order the measured cap rates of existing equal-byte plans better than Eq. 8?
- Goal line: find novel, theory-grounded methods that allocate the runtime memory that grows with batch x length
- Budget: 8 GPU-h
- Opened: 2026-12-20 17:33

## Notebook
- 2026-12-20 17:41 Design (PI+Codex blind, process/consults/1220-1720-termcost/compare.md): c_{j,h}(b) = mean_t (g_{j,t} . d_{j,h,b,t})^2, g = d log(1-p_close)/d h_j at read tokens (second readout d log p_close), d = rep178 projected readout error under actual quad/PW; traces 0-11 of split178 (non-benchmark). Gate (frozen before looking): plan sums must order measured cap rates of existing equal-byte plans better than Eq. 8, incl. >= 1 pair where they disagree. Build delegated to a Sonnet agent (bulk code, gs15 GPUs 1-7, self-tests: finite-diff grad, teacher argmax match, read-position match).

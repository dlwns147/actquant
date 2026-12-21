# E-0187 (lab investigation)
- Question: Solution from the E-0185 mechanism without future-read prediction: does deferred commit (re-encode the GDN state every p writes, intermediate writes replayed from a short bf16 k,v,a,b buffer at read) reduce per-byte damage more than spending the same bytes on width, on ALL GDN heads at equal measured bytes vs HX1017+quad?
- Goal line: Build our own theory-grounded per-head state width cost model that beats published state methods at equal measured memory
- Budget: 24 GPU-h
- Opened: 2026-12-21 23:25

## Notebook
- 2026-12-21 23:25 ideas i1 started, blind, input only: decision=Claude Fable, design=Codex astra, outside=Claude Opus -> experiments/E-0187/ideas/i1/<angle>/answer.md; note what you take, set aside and why
- 2026-12-21 23:25 review v1 started on plan.md (Codex astra low)

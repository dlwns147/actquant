# Areas (batch 261214-0750-statemix; facts only)
- Goal: CHARTER D1 (G-31 b) joint KV + recurrent-state allocation on Qwen3.5-4B (W4 AWQ fixed; 24 GDN + 8 attention layers); win = beat KIVI g128, GGA+PW, PM-KVQ at equal measured runtime memory on long output (MATH, cap 16K), no loss on long input.
- User words D-094: a family of per-sequence memory caps; KV and state re-optimized jointly as output grows. D-095: "kv state 세팅과 별개로 어떻게 특정 메모리 및 늘어나는 토큰 수에 맞춘 최적의 KV state 최적화 세팅을 탐색할건지에 대한 방법도 필요함".
- Areas: recurrent state; mixed precision; kv cache; memory budget; allocation search.
- Frontier rows: PM-KVQ (dense row 5), HqeKV, MultiAlloc (dense 1 / 2); GGA+PW (hybrid row 2), arXiv:2611.38968 HybridQuant (hybrid row 1); StateTier arXiv:2612.07603; Lost in Rounding arXiv:2611.12127; BreadthKV, R-KV.
- Byte facts: KV bytes/token (8 attention layers) = 2,048*b + 512; fp32 GDN state 50,331,648 B (768 heads, 65,536 B each); conv 1,179,648 B; GGA@4+PW 9.09 MB; all-fp16 heads + PW queue 26.79 MB.
- Measured records: see observations.md (E-0118 probes p1-p3 at caps 64-160 MB, E-0111, E-0100, E-0109, E-0117, E-0119, E-0120).

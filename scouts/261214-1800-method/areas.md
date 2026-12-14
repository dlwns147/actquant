# Areas (batch 261214-1800-method; facts only)
- Goal: CHARTER D1 (G-31 b): joint KV + recurrent-state allocation on Qwen3.5-4B (W4 AWQ fixed); beat KIVI g128, GGA+PW, PM-KVQ at equal measured runtime memory on long output (MATH, cap 16K), no loss on long input. User D-094 / D-095 / D-096 / D-097 (process/directives.md).
- Areas: recurrent state; mixed precision; kv cache; memory budget; allocation search.
- New fact: E-0118 p5 (observations): the best state plan per cap beats PK at every cap 80-160 MB (+29 ... +7.2), +1.4 at 192 MB; accuracy is non-monotone in state bytes at a cap.
- New fact: E-0118 p6: long-horizon trace-replay JSD (last512 / pos8-16K) ranks 41 measured cells with Spearman -0.95 vs accuracy; short windows (pre512, pos0-2K) do not (+0.07 / -0.16).
- New fact: E-0118 p7: no long-input loss of the state plans vs PK at equal cap at 64K and 128K.
- Byte facts and frontier rows as in scouts/261214-0750-statemix/areas.md.

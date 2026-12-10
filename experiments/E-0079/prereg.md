# E-0079 — priced-PARK facts for C-0160 (inherited vs read damage of 2-bit KV in a hybrid)
kind: feasibility (no win / kill predictions; not a result on C-0160). Where: gs15 GPU 7; <= 5 GPU-h.

## What it measures (Qwen3.5-4B; weights BF16, FP32 recurrent state, only attention KV compressed with E-0068's KIVI;
## development data: stored BF16 thinking traces on GSM8K TRAIN items, E-0067 / E-0066; no test item)
Split traces A (score) / B (held out) by item before anything runs (seed 79079); about 32 traces reaching 8K if that
many exist. Teacher-forced NLL is scored on the same tokens in every arm.
1. Full KV2 excess NLL over full-precision KV at 2K and 8K history, per trace.
2. Per attention layer l and K/V width b in {2, 3}: (i) INCREMENTAL score: layer l alone at b from the first token,
   cache written and read step by step (or in blocks small enough to match step-by-step NLL to 1e-3 nats on 2 traces);
   (ii) READ-ONLY score: the clean full-precision rows of layer l rounded to b once, no propagation into later rows.
3. Picks: at the byte budget of uniform KV3, choose per-layer widths in {2,3,4} under each score (exhaustive or DP on
   split A). Compare both picks and uniform KV3 on split B, evaluated incrementally.
4. Small paired sample at 8K: H = inherited share = excess(rows written under KV2 reads, stored at 4 b) / excess(full
   KV2); and the same with the clean recurrent state supplied while the rows are written. Trace-level bootstrap;
   projected intervals at the available trace count.

## Decision after it (fixed by the gate; all must hold to continue)
- full KV2 excess at 8K >= .020 nats;
- the two picks differ AND the incremental pick has lower held-out NLL (paired 95% interval below 0);
- projected intervals separate H = .30 from .15 and a half from a quarter removal.
Any failure -> C-0160 is dropped (same pick or excess < .020 -> graveyard). No override after seeing the numbers.

# Leads (PI ideas; scouts develop or drop each with a reason; stage 2 only)

## L1
Source: E-0117 (observations 12-13: a 512-token teacher-forced window scores one GDN head fp32->int8 at per-token KL 4e-7) vs E-0100 (whole running state bf16 -23.8 points at 32K).
Question: what horizon / surrogate must a search over decode-time KV x state schedules use so that its ranking of state actions matches end-of-trace accuracy?

## L2
Source: this repo's own per-layer mixed-precision NAS (search.py: NSGA2 + surrogate over per-layer weight / KV bits / KV pruning, wikitext2 JSD objective) and PM-KVQ's integer programme.
Question: can one offline search over (cap M, output length t) -> (KV widths, state codec per head / layer) produce a schedule table that an online decoder looks up, and how does it compare with PK's hand-set schedule at equal measured bytes?

## L3
Source: E-0109 (GGA+PW at 5.78 / 6.70 / 7.60 b does not close the long-output gap) and E-0100 (bf16 state worse than 5.78-b GGA+PW); observations 12-13.
Question: does an allocation menu in which some GDN heads or layers stay fp32 (no per-step rounding) give the search intermediate state points between 9 MB and 50 MB?

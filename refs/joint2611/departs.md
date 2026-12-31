# Joint KV + state (2611.38968v1) -> arm S (static uniform)
Original: E-0054/hybridquant @5032cac (scripts/run_grid.py runs as released: step 173).
| difference | who chose it | user knows |
|---|---|---|
| no error feedback | user | yes |
| PW queue on | user 12-28 | yes |
| state codec = the common one (GGA+PW nearest), not their asymmetric code | ours | told 12-31 16:4x |
| loss grid taken without PW and with their codecs | inherited | told 12-31; user: put PW in -> step 356 |
| KV = common code with the exact window | user | yes |
| prompt state rounded every 128 tokens | inherited | told 12-31; repaired |
| loss grid 356 (WITH PW, user 12-31): state read in FP32 (engine: kernel precision; library op: BF16); coded KV rotated back, rounded to BF16 once more (engine keeps it rotated); one sign pattern a window | ours | in tables' notes, not told yet |

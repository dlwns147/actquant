# E-0167: equal-byte plans from a first-power width price

status: p1 done (local CPU)

## p1
Exact per-head DP at 6,998,368 B and 9,108,064 B under native Eq. 8, first power, squared, the same two with the real step ratio, and C_w. Native reproduces P52DB7 (768/768). First power changes 144 heads (squared 42), moves 172,032 B (108,544 B between layers), +30 % under native price, −24.7 % under its own; plan-to-plan stream spread 80 heads vs price effect 110. Feedback head 22/16 stays at width 2. Plans frozen in results/plans/. Full text: results/probes/p1.md. Code: code/p1.py, code/p1_streams.py.

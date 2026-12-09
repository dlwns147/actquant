# E-0074 — feasibility check for C-0157 (fast- vs slow-time-constant head protection of low-bit GDN state)
kind: feasibility (PARK; no win / kill predictions; not a result on C-0157). Where: gs15 GPUs 1, 6, 7 (idle); <= 8 GPU-h.

## What this check measures (development data only: MATH TRAIN items (not MATH-500), Qwen3.5-4B, thinking, 8K cap,
## greedy and the E-0064 sampler; weights / KV BF16, only the GDN state quantized)
1. Head ranking from weights only (A_log, dt_bias -> per-head time constant tau_h); compare with the empirical tau of
   E-0067's probe (Spearman) and list the fastest / slowest head sets that fit the extra-byte budget.
2. Arms at equal stored state bytes (codes + scales + pivots + queues counted; budget = GGA@44+PW-S8's 5.784 b/value):
   U (uniform base + extra bits spread), F (base 4-bit + extra bits on the fastest heads), S (same extra bits on the
   slowest heads) — F and S use the SAME codec (RTN; extra bits only; no PW queues in either), and G+PW (E-0067's
   GGA@44+PW-S8). Plus BF16. 100 dev items each.
3. Precision (Codex): paired discordance F vs G+PW and F vs S; projected 95% half-width at 300 items; can a 3-point
   non-inferiority margin (F vs G+PW) and a 6-point F - S difference be resolved?
4. Accuracy, cap_open_think rate, tokens, failure types per arm; cost per arm; projected GPU-h for 300 MATH-500 items x
   arms at 8K and 16K.

## Decision after it
A prereg for C-0157 is written only if (a) the projected 300-item half-width for F - (G+PW) is <= 0.03 and for F - S
<= 0.05, (b) F and S differ on dev by >= 0.04 in either direction or in cap_open_think by >= 0.05, (c) the verdict
fits <= 40 GPU-h. Otherwise C-0157 parks with the numbers.

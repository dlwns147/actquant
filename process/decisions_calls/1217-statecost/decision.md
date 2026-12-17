# Decision: how to price state heads for the D1 state allocator (E-0128), 12-17 19:5x
Context: head DP from single-head JSD costs (fp32, W4, KV OFF, WikiText 2048-token windows, last 512 scored, stride 128,
PW never engaged) lost 8.8 points vs the gradient head DP at 4.45 bits/value (MATH p12 dev, K3 KV). p71: wrong answers are
94-96% 16,384-token cap hits; cap-hit rate follows accuracy; WikiText whole-plan JSD does not order the plans. p73: the
gain of the group-corrected plan sits in layers 10-17; with K3 KV ON, layers 0-11 state costs shrink (masked by KV noise),
so KV-off pricing under-prices 10-17. User (12-17): final KV will not be fixed at 3 bits; asks how to solve the
generation-length problem; groups are rejected (G-62); stride 1 rejected; state first, no KV+state work until state settled (G-65).
Options:
 A. Finish p75 as briefed: all 768 heads re-priced with K3 KV on, stride 16, WikiText windows; head DP; accuracy.
    Changes: whether deployed-KV pricing alone fixes the 4.45-bit loss. Ready (smoke running). ~10 GPU-h, ~4 h.
 B. KV-conditioned state cost: measure each head at 2-3 KV levels (off, K4, K3 or K2) on a subset, fit a per-head masking
    model (state cost as a function of downstream KV noise), then price for any KV plan. Changes: whether one model
    covers the later joint plan. Needs design; ~15 GPU-h.
 C. Length-aware proxy: price heads on long MATH reasoning traces (teacher-forced saved generations, p72 harness, scored
    over positions up to 16K, deployed PW cadence from p74 once its replay passes); DP on that. Changes: whether the
    proxy must see thousands of tokens to predict cap hits. p72 running (by-position JSD, 3 seeds); p74 replay not passing.
 D. Another goal: the math model deliverable (cak1 open items eps_safe, KV side of A5, KV:state scale) - no GPU.
Portfolio: last six first tests all E-0128 state pricing (p64-p75); the D1 method is still missing.

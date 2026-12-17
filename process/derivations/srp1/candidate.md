## K5
```gaps
gaps:
- title: "State: re-injection-corrected gradient price (sensitivity x replayed injection, width-dependent) instead of GGA's one-step gradient-weighted rounding error"
  root_question: "Does pricing a GDN head's state width by its gradient sensitivity times the exactly replayed codec injection (which E-0139 showed is 130-270x below one-step and width-dependent) give better state plans than GGA+PW's one-step gradient-weighted allocation at 4-6 bits/value?"
  contribution: "GGA, STEP and PACE score state precision by one-step rounding error (optionally gradient-weighted). Coherent re-rounding of a gridded state makes the real injection far smaller and non-uniform across heads (top-20% set changes 28-33% in layers 6-11); a price that uses the replayed injection and the measured lifetime corrects exactly those heads."
  hypothesis: "price_h(b) = sum_t g_t^T Cov(replayed injection_h,b) g_t (2K Eq. 8 sensitivity, replayed injection); DP over heads at fixed bytes."
  rival: "GGA+PW rule; our 2K Eq. 8 one-step DP (current best: +3.7 at 9.09 MB, +16..19 at 7 MB group)."
  win_kill: "WIN: beats 2K Eq. 8 one-step DP on MATH dev at 7 and 9 MB by > 2 SE. KILL: ties within SE (then injection correction adds nothing at deployable widths)."
  arithmetic: "replay prices exist for widths 2-3 (E-0139 p1); widths 4-8 ~1 GPU-h; dev runs ~8 GPU-h."
```

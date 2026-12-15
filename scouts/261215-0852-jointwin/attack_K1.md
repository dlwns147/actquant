No other recipe in the inputs is as strong as the one K1 omits.

**Omitted recipe: K3 KV with a late state switch to the S20 codec (K3-LS20).** The state stays fp32 until the 96 MB cap binds, then the whole state switches to the head-mixed S20 codec. K1 rules out "revisiting the whole-state switch", citing E-0111 and batch 0145 K2. Neither covers this recipe:

- E-0111 compared the switch with PK at 144.83 MB, on the PK ladder. E-0121 p1 and E-0130 p1 later found that ladder loses to static K3 by +18.3 at 96 MB.
- K2 was a selector over fixed existing outcomes, not an executable online policy.

The direct measurement favours the switch. In E-0110, at KV3 and equal memory, a late switch beat static GGA+PW from token 0 by +0.048 [+0.004, +0.092] at 100 MB and +0.077 [+0.029, +0.125] at 150 MB. The likely reason is that it avoids the state codec's per-token cost before the cap binds. K3-LS20 at 96 MB has never been run. It uses existing kernels and needs no per-write merge scoring or frozen sensitivity calibration. That makes it the cheapest adaptive recipe built from the same codecs. K1's "independently adaptive controllers with a frozen split" control does not clearly include it, because K1 excludes whole-state switches by name.

**Outcome that selects it while K1's WIN fires:** 1,400 items at 96 MB give challenger 82.5%, K3-S20 78.1% and K3-LS20 82.0%. The challenger leads every listed competitor by more than 3 points (+4.4 over K3-S20), so WIN fires. Yet K3-LS20 ties it at lower build and serving cost and should be selected. The gain would come from deferring state compression, not from trading individual writes against KV refinements.

**Uncharged cost:** at 96 MB, K3 can hold only about 6.7K tokens beside the fp32 state ((96 − 51.5) MB / 6,656 B per token). Most MATH outputs pass that length (median 13.3K, E-0111 screen), so SnapKV-D eviction is the main way bytes are freed at this cap. K1's action menu (merge writes or drop refinements) leaves eviction implicit and does not count it.

**Repair:** add K3-LS20 as a required WIN comparator, and log how many tokens each arm evicts.

```attack
Strongest omitted recipe: K3 KV + late state switch to S20 (K3-LS20). The state stays fp32 until the 96 MB cap binds, then the whole state switches to S20. K1 excludes whole-state switches by citing E-0111 and batch 0145 K2. E-0111 tested the switch against PK at 144.83 MB on the PK ladder, which later lost to static K3 by +18.3 at 96 MB (E-0121 p1, E-0130 p1). K2 was a selector over fixed outcomes, not an online policy. Direct evidence: E-0110 (KV3, equal memory) found the late switch beat static GGA+PW from token 0 by +0.048 [+0.004, +0.092] at 100 MB and +0.077 [+0.029, +0.125] at 150 MB, likely by avoiding pre-bind codec cost. K3-LS20 at 96 MB has never been run; it uses existing kernels and needs no merge scoring or sensitivity calibration. K1's "independently adaptive, frozen split" control does not clearly include it.
Selecting outcome: n = 1,400 at 96 MB: challenger 82.5, K3-S20 78.1, K3-LS20 82.0. Challenger is > +3 over every listed comparator, so WIN fires, yet K3-LS20 ties it at lower build and serving cost and should be selected. The gain comes from deferring state compression, not from per-write exchange.
Uncharged cost: at 96 MB, K3 holds about 6.7K tokens beside the fp32 state ((96 - 51.5) MB / 6,656 B per token). MATH median output is 13.3K (E-0111 screen), so SnapKV-D eviction is the main byte action, and K1's menu leaves it implicit and uncounted.
Repair: K3-LS20 as a required WIN comparator; log evicted tokens per arm.
```

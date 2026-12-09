```launch
ok_to_launch: false
code_sha256: ed0d34a2167711d2aa12b7f7a1b9762411aeac24640cb7ab292b6df6d01257c8
issues:
- {where: "code/verdict.py:pooled → decide", registered: "WIN requires both lower bounds for the same correction to be strictly above 0.3. Equality fails.", computed: "With a raw gap of 20 and 14 remaining, 1 - 14/20 evaluates to 0.30000000000000004 and passes the strict comparison. The smoke output shows this boundary value in upper.d.S.", flip: "If both lower bounds for one correction equal exactly 30% and no other correction passes, HOLD can become WIN. The smoke itself remains HOLD because its raw gap is 9.", fix: "Compute f and d as (gap_raw - remaining_net) / gap_raw before taking percentiles. Verify that a lower bound of 6/20 fails the strict WIN gate. CPU fix before finalize. No GPU rescoring required."}
```
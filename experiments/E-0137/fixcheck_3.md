Review 3 raised one issue, and the body of `prereg.md` closes it.

**Issue 1** is the ACCEPT at 93 MB passing on the ledger alone, while the packed arena for D or G could break the 96 MB cap or the 3 MB gap. The body now has these clauses:

- **Arena measured per arm:** "The packed engine (E-0126, accuracy-equivalent per E-0126 p11) loads both frozen plans and measures its arena bytes for one 2,048-token request per arm, after verifying the loaded plan, the resident state dtype and every persistent buffer (PW queues) per arm."
- **Gating peak:** "Gating peak per row = packed arena(2,048) + (n_in + n_gen − 2,048) × K3 g128 KV bytes per token; the per-arm mean over rows gates."
- **Bounds and action:** "Require gating D peak ≤ 96 MB and gating G peak ≥ gating D peak − 3 MB … analyze137.py reads the arena bytes from an input file and returns 'unconfirmed (memory)' if either bound fails."
- **Decision link:** "Accept the claim if memory qualifies and the one-sided 95% lower bound is >0."

I applied the issue's counterexample to these clauses. Packed-arena overhead of about 3 MB or more beyond the ledger now enters the gating peak. A failed bound gives "unconfirmed (memory)", so ACCEPT can no longer pass on the ledger alone. The clauses also add the per-arm plan, dtype and buffer verification that the review said was missing. The ledger stays only as the dev-comparable report. This matches the fix and closure the review asked for.

I found no new conflict. The "Per-run peak = the deployment ledger" sentence and the gating peak are two different quantities, and the body labels them as report and gate. The 96 MB and 3 MB thresholds appear once each, and the dispositions repeat them without changing them.

```fix_check
issues:
- {issue: 1, status: closed, clause: "Gating peak per row = packed arena(2,048) + (n_in + n_gen − 2,048) × K3 g128 KV bytes per token; the per-arm mean over rows gates. The ledger stays the dev-comparable report. Require gating D peak ≤ 96 MB and gating G peak ≥ gating D peak − 3 MB ... analyze137.py reads the arena bytes from an input file and returns 'unconfirmed (memory)' if either bound fails."}
ok_to_lock: true
```

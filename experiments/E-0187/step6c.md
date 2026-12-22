# E-0187 step 6c: is the failure still reversible late? (review 1222-2145 D1; frozen 2026-12-22 before any output)
Prefixes: every step-6b HX continuation (80 items x 3 seeds) with no </think> in its first 4,096 tokens, cut there (their own text, generated under HX). Arms EX / SW / ST / HX as in 6b, switched at the
new cut; 2 fresh sampling seeds shared by the arms; horizon 4,096 more tokens. The HX arm is resampled, so "chosen because it was long" is in all arms alike.
R = tokens from the cut to </think>, truncated at 4,096; mean over a prefix's seeds, then over an item's prefixes; bootstrap over items 10,000 (rng 0). Also: share closed.
- LATE RESCUE: HX - ST CI lo > 0 and mean >= 300. The failure is sustained by error that keeps arriving, and stopping it ends the text even late.
- STORED LATE: not LATE RESCUE and ST - SW CI lo > 0. The damage has moved into the state by then.
- TEXT: HX - EX CI inside +-300: even an exact state does not help; the earlier trajectory carries it.
- else UNRESOLVED. All three differences reported.
Limits: Zebra, one model, one plan, diagnostic. RTXPro6000, ~1.5 GPU-h.

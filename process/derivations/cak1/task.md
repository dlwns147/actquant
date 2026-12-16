# Task: derivation cak1 (component D1, math part; user confirmed `deliverable: math` 2026-12-17 00:1x, G-46 "cak 계속 진행해봐")

Question: give a second-order model of the expected next-token loss (nats/token) of a mixed-precision plan over
(a) KV-cache units (per attention layer, K and V separately, width in {2,3,4}, KIVI g128, stored once per token) and
(b) recurrent-state head groups of a gated delta-rule (GDN) layer (width in {2,3,4,6,8}, GGA+PW codec, state
re-rounded every decoded token), so that KV and state costs are in ONE currency and a knapsack over measured bytes
can use them.

Start from earlier/candidate_cak.md (the PI's CAK model: E_t = A_t E_{t-1} + eps_t, Fisher-weighted observability
Gramian, noise regime vs swamping regime). Both gates (earlier/gate_codex.md, gate_claude.md) found it valuable and
objected to the derivation; answer each objection:
 O1 the swamping term uses only the mean lost write and misses the residual autocovariance across steps;
 O2 Eq. 8's squared future gradient is not the expected Fisher (state when they coincide, or bound the gap);
 O3 a noise-only Gramian rival may satisfy the same predictions; state what the swamp term predicts that the noise
    term cannot (a falsifiable difference);
 O4 lost-update physics (2610.15709) and a Gramian cadence model (2609.30950) are published: say exactly what you
    extend.
Also required by the facts (facts/facts.md):
 R1 derive the KV:state exchange rate (F7's alpha) from the model instead of fitting it, and how it should move with
    the total budget (72 vs 82 vs 93 MB);
 R2 explain the cliff between 7 and 9 MB of state (F5) and why a 3-bit option helps only there (F6);
 R3 explain non-additivity (F2: within-group sub-additivity, whole-plan over-prediction 0.61-0.76) and give the
    corrected aggregation (cross terms) or the condition under which additivity holds;
 R4 explain why stride-128 teacher-forced JSD mis-ranks state heads while Eq. 8 ranks them right (F4), using the
    cadence (re-round every token vs every 128 tokens).
Decision it serves: the cost used in the joint KV x state knapsack (D1) and the budget split rule; the next
experiments may only resolve the stated assumptions/constants, at stride >= 128 or by gradient / one-step write
statistics (no stride-1 runs, user rule G-44).

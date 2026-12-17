# Decision: areas of the next scout batch (D1)

Codex picks the areas itself from the frontier (no options given).

New input since the last batch (261218-0109-ChTN, state-only, areas: recurrent state; gated deltanet; linear attention;
low-rank; repetition):
- E-0141 p1 closed REJECT (C-0167 killed, G-0172): a fixed key basis r=16 + 4-entry ring of recent off-subspace writes vs
  equal-byte static rank 20 cuts readout error only 1.20-1.22x and worsens rollout write error (0.90-0.91x) in 2-16K;
  gain only on decay < 0.9 heads (2.6x), loss on > 0.999 heads.
- nsm1 (vector / matrix GDN state cost model, user G-78): proof valid, predictive not ready; open A7 (same-layer cross terms
  through o_proj), A1 (emitted read vs fp32); E-0139 p2 checking A7.
- E-0138 p1/p3: long-horizon prices (B, C) RETIRED (-8.75 / -18.75 vs 2K Eq. 8); within-layer optimal assignments differ
  between price tables in 24/24 layers.
- In flight: E-0142 (K2 step 0: fp32 vs carried 7 MB state from 4K), E-0140 (backward-free long-horizon state prices).
- Count of distinct untested questions with a viable first test in flight: 2 (E-0142, E-0140) vs 8 gs15 GPU lanes, 4 idle.

Charter: D1 = ONE joint KV x state plan; claim = shared budget whose best KV:state split moves with memory and output length
(D-126). The last two batches were state-only; the KV side and the joint split were not scouted in them.

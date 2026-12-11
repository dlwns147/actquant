# E-0047 — Hybrid stack on tf5 + feasibility for C-0145 / C-0146 (T-4, D-024)

- Id: E-0047
- Type: engineering + feasibility (PROCESS.md step 1, PARK -> feasibility). No result on either claim's contrast.
- Gap: no code in this project runs a linear-attention / hybrid model, or quantizes a recurrent state; C-0145 and
  C-0146 (both gates PARK) need facts before a prereg.
- Code change: new, in /login2-data/leesangjun/SJ/actquant/search_tf5 (model/tf5/hybrid/ or similar; 4.x files and
  E-0045 / E-0048 files untouched; list every changed file).
- Part A (stack): pick 1-2 hybrid models available in transformers 5.26 that fit one 96 GB GPU, preferring
  Qwen3.5-4B (GDN + attention; the gates' reference) and one Mamba-2 / attention hybrid if one fits (Nemotron-H /
  Falcon-H1 / Jamba-mini class); reuse /SSD/huggingface on gs15, else copy once. Implement on them: weight RTN /
  HQQ-style per-linear bits (as the search space's W axis), KIVI (bits, group) on the full-attention layers' KV,
  and fake quantization of the recurrent state (per layer / head bits, group along the key dimension, written back at
  every update = the quantized-writeback regime, and the snapshot regime used by GGA), with a per-layer config dict.
  FP16 must reproduce the stock model's logits (max |Δ| <= 1e-3 in bf16 noise) on 8 prompts.
- Part B (feasibility, development data only, never verdict items):
  - C-0145: on synthetic multi-record lookup (16 records, keys sharing a 4-8 character prefix, 4K-16K tokens,
    fresh generator seed): (i) wrong-record rate per allocation (FP16; state 4-bit all layers; state 4-bit only in
    the candidate "address" layers; matched-excess answer-token-NLL control) on 200 prompts; (ii) whether the
    address chain is localizable: per-layer state-restore recovery of wrong-record answers (top 3 layers' share);
    (iii) base rates and the paired SE of the address-vs-control contrast.
  - C-0146: at nominal 4 and 6 state bits, the allocation chosen by GGA (snapshot residual x squared future-loss
    gradient, Eq. 7-8 of arXiv:2610.39931) and by the direction count (lost + reversed updates per head), at equal
    state bytes: the disagreement rate between the two allocations (share of heads with different bits) and whether
    a GGA replica reproduces the paper's allocation-only gain direction on 64 prompts.
- Breakdown: model, context length, layer type (attention / recurrent), state bits.
- Recorded: per prompt the generated answer, parsed record id, failure type (wrong record / splice / malformed), gold
  answer-token log-probs; per layer the state error norms and restore recoveries.
- Win / kill (feasibility; aggregates, group "all"):
```predictions
- {role: win, metric: wrong_record_rate_state4, group: all, direction: above, threshold: 0.03}
- {role: win, metric: alloc_disagreement_4bit, group: all, direction: above, threshold: 0.15}
- {role: kill, metric: wrong_record_rate_state4, group: all, direction: below, threshold: 0.005}
- {role: kill, metric: alloc_disagreement_4bit, group: all, direction: below, threshold: 0.05}
```
  (each row decides its own claim: C-0145 needs >= 3% wrong-record answers to have units; C-0146 needs the two
  scores to disagree on >= 15% of heads, else its contrast is unattainable.)
- Units per arm: 1          # aggregate rows
- Budget: <= 24 GPU-h on gs15 free GPUs (tf5 image); executor Opus <= $15 per call.
- Where: gs15 (tools/gs15, actquant:tf5-gs15).
- Actions: a claim whose row wins -> its decisive prereg (with the Claude gate's design fixes recorded in the claims);
  a claim whose row kills -> parked with the measured reason.

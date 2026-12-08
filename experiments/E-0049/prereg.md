# E-0049 — Feasibility (redesign): a faithful GGA baseline for C-0146

- Id: E-0049
- Type: feasibility (PROCESS.md idle lane (c): a strong / moderate PARK question with a recorded defect, redesigned).
- Gap: E-0047 found the direction-count and GGA state-bit allocations disagree on 84% of heads, but our GGA replica was
  worse than uniform (answer NLL +0.319, SE 0.088 at 4 bits), so C-0146's rival is not established; arXiv:2610.39931
  (GGA, Eq. 7-8) reports an allocation-only gain. A decisive test against a broken rival would be a strawman.
- Estimand: GGA's allocation-only gain over uniform at equal state bytes (nominal 4 and 6 bits) on the paper's own
  setting reproduced as closely as available (its model family / GDN state shapes, its calibration data and size, its
  quantizer and grouping, its task endpoints), with paired intervals; plus the same gain on our lookup prompts.
- Code change: new (experiments/E-0049/code; reuse search_tf5/model/hybrid from E-0047, do not edit it unless a GGA bug
  is found there: then fix it and list the change).
- Do first: an audit of E-0047's GGA against the paper text (Eq. 7-8, the gradient used, snapshot vs trajectory,
  per-head vs per-channel cost, the DP / greedy allocator, quantizer, calibration length); list every deviation.
- Units: the paper's endpoints (or the closest we can run: e.g. 200 items of its reasoning / LM tasks) + 200 of our
  synthetic lookups (fresh seed); paired by item between uniform and GGA.
- Breakdown: model, state bits, task, context length.
- Recorded: per item outputs, answer log-probs; per head the GGA cost and the bits chosen.
- Win / kill:
```predictions
- {role: win, metric: gga_minus_uniform_nll_4bit, group: all, direction: below, threshold: 0}
- {role: kill, metric: gga_minus_uniform_nll_4bit_lower95, group: all, direction: above, threshold: 0}
```
  (win = GGA is at least not worse than uniform on the paper-like setting, so it can stand as the rival; kill = GGA is
  significantly worse than uniform even when faithful -> C-0146's rival becomes uniform / the accumulated-writeback
  score, and the claim is restated before any decisive prereg.)
- Units per arm: 1          # aggregate rows
- Budget: <= 12 GPU-h on gs15 free GPUs (tf5 image); executor Opus <= $15.
- Where: gs15 (tools/gs15).
- Actions: win -> C-0146 decisive prereg (direction vs faithful GGA vs uniform at equal bytes, with the accumulated-
  writeback rival from the Claude gate); kill -> restate C-0146 and send it back to the value gate.

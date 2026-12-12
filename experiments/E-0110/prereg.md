# E-0110 — PARK check (<= 2 GPU-h per kit 616e7e0): late whole-state switch fp32 -> GGA+PW at the budget-binding token (batch 261213-0617-dynalloc K2; also K1's core arm)
kind: bounded feasibility measurement. Suite v1 deviation: vLLM fake-quant runner (D-088), memory = codec bytes.
- Missing fact (Codex gate, K2): the reachable failure fraction of the matched whole-state switch: on eligible items, how many runs fail
  (wrong / capped) when the state is fp32 up to the token where a per-sequence reservation binds and GGA@4+PW after it. < 36 failures at
  n = 600 (scaled: < 6 % of eligible items) retires the partial-state tier; >= that, with paired headroom, warrants the partial-state test.
- Arms (KV3 g128 everywhere): K (fp32 state throughout), K3S5 (GGA+PW throughout; existing rows), LS (late switch: fp32 until generated
  length t*, then encode the live fp32 state into GGA@4+PW codes, empty PW queue, continue compressed). t* from the reservation: budget
  M in {100, 125, 150} MB per sequence, t* = the length where KV3 bytes + 50.3 MB fp32 state reach M (switch frees 41.2 MB).
- Items: MATH e90 + ZebraLogic (100) with A0 output >= 4K (those where the switch can matter), cap 16,384; same seeds as E-0108.
- Read: per budget, accuracy of LS vs K3S5 and vs K truncated at the same budget (E-0108 memory re-read), failures of LS (count), first
  divergence after the switch; paired bootstrap. Also the switch cost: one encode per layer at t*.

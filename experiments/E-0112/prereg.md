# E-0112 — PARK check (CPU, zero GPU): admission upper bound of early GGA+PW running state under continuous batching (adopted-as-PARK K1, batch 261213-0526-joint-pi)
kind: bounded feasibility (kit 616e7e0). The gates' missing fact (Claude gate, verbatim intent): zero-GPU optimistic admission upper bound
(switch cost 0) for an early-GGA+PW running state vs always-fp32 + KV3 and PM-KVQ + fp32, under the charter's (batch, seqlen) cap with fixed
batch slots, from E-0108 / E-0109 per-request lengths and codec bytes; cheapest measurement: byte replay on those length records (CPU).
Decision: no extra admitted request at any memory pressure -> REJECT, the switch path is retired for serving (repair: settled); extra
admission at some pressure -> proceed to the matched serving comparison (Codex gate's missing: measured switch peak, real headroom,
paired block variance on 4 dev blocks).
- Inputs: per-request prompt and generated lengths of every arm (E-0108 MATH x17 prod rows, zebra_prod, E-0109), codec bytes (E-0108
  joint108 kv_bytes / ST, g128 scales, bf16 window, PW queue); GPU memory of one RTX PRO 6000 minus weights / workspace (engine98x peak).
- Replay: requests arrive in item order (and 3 random orders), each admitted when its projected bytes fit; projection per policy
  (always fp32 + KV3; GGA+PW from the start + KV3; fp32 then GGA+PW at the reservation; PM-KVQ-style progressive KV + fp32). Report
  admitted concurrency over time, makespan in decode steps, and the accuracy each request would have (from its arm's row, truncated where
  its policy caps it).

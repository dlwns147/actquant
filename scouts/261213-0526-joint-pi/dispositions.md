# Dispositions (PI, 2026-12-13 23:4x, kit b74ed7c audit; scope D-089 / D-094)
- K1 (continuous batching: early state compression, KV rewrite at switch): PARK both (Codex strong, Claude moderate); check = zero-GPU optimistic admission upper bound (switch cost 0) vs always-fp32+KV3 and PM-KVQ+fp32. queued: probe after E-0117 (offline, from E-0111 length records).
- K2: withdrawn — both REJECT strong/moderate (strawman rival).
- accept_if (K2: KV3+FP16 state arm G, whole-trace dNLL; re-gate conditions): not applied — K2 withdrawn (both REJECT); the dNLL whole-plan criterion is reused by E-0117 Stage A.

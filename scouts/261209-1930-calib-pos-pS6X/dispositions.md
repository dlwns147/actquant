# Dispositions (PI 19:35)
- K1 (write erasure set by the delta rule's per-step change; decides fix type above ~6 b): Codex REJECT incremental. Not adopted.
- K2 (write-through: state errors harm outputs via KV rows; read-weighted allocator): Codex MERGE moderate into C-0154, Claude REJECT incremental (clean-KV recompute re-measures E-0069's 0.66; ratio unstable at a ~0.015-nat tail; the read-weighted allocator needs reads before they happen -> a length-calibrated per-layer weight; weak GGA comparator). Cautious verdict; not merged.

# E-0121 — KV {4,3,2} + mixed-precision KV x state plan surface (probe container, no verdict)
- Status: probes only (feasibility facts for the D1 method prereg that follows E-0118). Not locked; no WIN / KILL.
- Why separate from E-0118: E-0118's probes p1-p7 already approach its 64 GPU-h; this question (D-097) adds a KV menu.
- User words D-097 (12-14 10:xx): "kv 는 4 3 2 하고 마찬가지로 mixed 가능하면 해" — PI reading: KV uses the {4, 3, 2}-bit menu (KIVI g128) instead of the 16->8->4->2 PK ladder, and KV may be mixed per layer / head / K-V like the state plans; measure the joint KV-plan x state-plan surface at fixed caps.
- Units: E-0118 items/pilot118.json (120 dev items, 30 per A0-length bin) x seeds 0-2; never E-0118's future verdict items.
- User restated (12-14 10:xx): "kv는 4 3 2 g128하고 가능하면 mixed precision" — every KV arm, uniform, progressive and mixed, uses KIVI group size 128 (no other group size); mixing is over bit widths {4,3,2} only.

# Decision: what the next modeling line is, now that the state line has no live candidate (G-80 / G-81)

Facts since 12-18 morning:
- State (G-81 first): srp1 closed (same choice as Eq. 8); stb1 closed negative (G-0173); oMK7 batch: K1 OP-Eq8 = clean Eq. 8 (E-0144, G-0174),
  K3 drr1 known (explanation only), K2 C-0174 PARK: E-0145 native K3 exchange margin spans 0 (SE 130-380x too large) because with K3 writes open
  any state injection flips KV codes and gives a finite response ~100x the linear Eq. 8 price, heavy-tailed; K3 off: linear. 2K Eq. 8 remains
  the state pricing; we have no own state model that beats published state modeling.
- User G-80/G-81: short term a STATE model better than GGA+PW / PACE / STEP modeling, then a KV model better than KIVI / PM-KVQ / KVmix / MultiAlloc /
  HqeKV modeling; the joint split after. D-138: experiments only when the modeling needs them.

Options (each with the decision it changes, readiness, cost):
1. KV model now: C-0170 "KV precision cost from signed task margins under exact attention reweighting" (pOCl K1; gates REJECT strong/moderate,
   valuable -> Derivation queued after the state model). Changes: the KV side of D1 pricing. Ready: task text exists in the batch; cost: one
   Codex derivation + review (~1-2 h), no GPU.
2. State re-ask: a scout batch on the new fact (state error transmitted discontinuously through KV code flips at quantized KV, ~100x the
   first-order price; no published state allocator models it). Changes: whether a state model of our own can exist. Ready: frontier fresh
   (12-18); cost: batch ~1.5 h + gates.
3. Both in parallel (1 on Codex derivation, 2 as a batch).
4. Joint split law C-0171 (pOCl K3; queued after both axis models). Changes: the KV:state split; not ready by G-80 order.

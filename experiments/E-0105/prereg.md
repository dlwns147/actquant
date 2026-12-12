# Preregistration — E-0105: Is recurrent-state compression damage recoverable by promoting the state mid-generation? (Stage A of L1, batch 261212-2153-pi-lenswitch)

**In plain words**: On the hybrid Qwen3.5-4B, compressing the recurrent state is cheap per MB for short outputs but ruins long
ones (E-0100). A length-scheduled method would compress the state early and give it full precision once the KV cache has
grown. That only works if the damage done by the compressed state so far is not already locked in. We run the compressed
state for t tokens, then switch it to full precision, and count how many runs that would have failed now finish correctly.

- Type: poc (Stage A of candidate L1; value gates running in parallel, D-074)
- Target claims: new (L1 thesis: the optimal KV / state split is a function of generated length)
- Code change: small-to-new (engine98i: per-row state codec switch at generated step t; re-prefill continuation runner)
- Depends on: none (engine98i accepted 12-12, D-081)
- Size: eligible items = E-0100 items where R (KV4 + fp32 state) is correct and S5 (KV4 + GGA+PW state) is capped, from
  raw98g (expected ~100-130 of 400) plus short200 (engine98i) if any. Binomial SE of a recovery share at n=100 <= 0.05;
  win / kill thresholds are >= 6 SE apart.
- Inputs: /SSD/actquant_rloop/E-0100/raw98g/{R,S5}_*.jsonl (gen_ids, n_tokens, acc via finalize), E-0100 item files,
  engine98i code (experiments/E-0098/code: engine98i.py, packed98i.py, run100i.py, state98f.py), E-0100 arms100.py.
- Question: On items where a GGA+PW-compressed state makes the run cap but fp32 state finishes correctly, what share
  finishes correctly when the state is promoted to fp32 after t generated tokens (t in 1K, 4K, 8K), above a re-seed control?

## Arms (all W4 awqclipstd, KV4 Hadamard KIVI packed, engine98i, think mode, cap 32,768, sampler and per-item seed as E-0100)
- H_t (handoff, the method's mechanism): S5 state for the first t generated tokens, then the stored state is decoded to
  fp32 and the row continues with the fp32 state (no codec) to the cap. t in {1024, 4096, 8192}.
- X_t (text-only control): prompt + the S5 run's first t generated tokens re-prefilled with fp32 state + KV4, continue
  with R. Separates "damage carried by the text" from "damage carried by the state".
- C (re-seed control): R run with a different sampling seed from the start (how often R itself fails on these items).
- S5 and R (existing raw98g rows): reference endpoints.

## Metrics
- Primary: recovery_t = share of eligible items correct under H_t; reported net of (1 - acc_C).
- Secondary: same for X_t; cap rate; tokens; first-loop onset; per fp-length bin.

## Predictions
- WIN (handoff feasible -> Stage B method contest): recovery at t=4096 >= 0.50 above the control.
- KILL (damage committed early -> L1 dies): recovery at t=1024 <= 0.15 above the control.
- Otherwise HOLD; H_t vs X_t says whether the damage sits in the text or in the state.

## Analysis
Paired by item; bootstrap 95% CI over items; breakdown by fp-length bin, MATH level, t; read 10 example transcripts
per arm around the switch point.

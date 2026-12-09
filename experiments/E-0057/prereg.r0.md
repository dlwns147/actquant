# E-0057 — Feasibility: wrong-record retrieval under state quantization WITH writeback during ingestion (C-0145 revival, T-4)

- Id: E-0057
- Type: feasibility (PROCESS.md idle order (c): C-0145 was PARK strong / moderate at both gates; G-0164's recorded defect
  is the low excess wrong-record rate, and its audit names the untested route: state writeback DURING context ingestion).
  It measures whether a regime with >= 10% excess wrong-record answers exists; no result on C-0145's address-vs-control contrast.
- Gap: published state quantizers for Gated-DeltaNet hybrids (HybridQuant arXiv:2611.38968 §6.6, GGA arXiv:2610.39931,
  PACE arXiv:2610.29545) quantize the recurrent state once after a full-precision prefill or only during decode;
  STEPQuant (arXiv:2609.38169 App. F) packs the state between prefill chunks, so chunk-boundary rounding reaches the keys
  of later chunks. Whether that ingestion path makes a hybrid return valid-but-wrong records (rather than malformed
  text) is unmeasured; E-0047 quantized only after an FP prefill (6/200 wrong records at 4-bit, 5 in excess of FP).
- Parent: C-0145 (parked) / G-0164 (revive_if >= 10% excess wrong-record rate in some state-bit / length / record-count
  regime; ingestion writeback named as a valid route) / E-0047.
- Premises: E-0047 (audit pass) state writeback sanity NLL on Qwen3.5-4B: 8/6/4/3/2-bit 2.065 / 2.050 / 2.043 / 2.160 /
  3.864 (decode-only writeback); FP lookup baseline wrong-record rate ~0.5% (1/200).
- Strongest comparator: none at this stage (a rate measurement); the decode-only regime (E-0047's) is run as arm
  s3_dec to show what ingestion writeback adds.
- Estimand: excess wrong-record rate (arm minus FP, paired by prompt) of 3-bit state writeback during ingestion at 32K
  with 64 records on Qwen3.5-2B.
- Hypothesis: rounding the state at every 64-token prefill chunk boundary corrupts the recurrent context that later
  GDN layers fold into the attention layers' keys, so the model picks another well-formed record: >= 10% excess at 3-bit / 32K.
- Rival mechanism: (a) storage account (HybridQuant §6.6): retrieval is bounded by the attention KV; state rounding
  degrades reasoning and fluency, so ingestion writeback raises malformed / off-format outputs, not wrong records
  (excess wrong-record < 5%). (b) collapse account (arXiv:2610.15139): low-bit state collapses, so errors are
  malformed text at every length (wrong-record share of failures stays small).
- Code change: new          # chunk-boundary state writeback during prefill in the E-0047 hybrid stack (Opus)
- Inputs: the E-0047 hybrid stack in /SSD/actquant_rloop/work/search_tf5 (hybrid model wrappers, state fake-quant:
  per-head group along the key dimension, writeback regime; KIVI on full-attention layers) and experiments/E-0047/code
  (c0145.py lookup generator, parsing into correct / wrong_record / malformed / splice); Qwen3.5-2B at
  /SSD/huggingface/Qwen/Qwen3.5-2B (D-051).
- Units: one fresh synthetic multi-record lookup prompt (64 records, keys sharing a 4-8 character prefix, the query asks
  one record's value; generator seed 57057, prompt hashes checked: zero overlap with E-0047's seeds), scored as
  wrong_record = 1 when the parsed answer is another record's exact value, else 0. 200 prompts per length, the same
  prompts in every arm.
- Units per arm: 200
- Pairing: paired
- Arms (per length 8K and 32K; state groups as in E-0047; conv state BF16; weights and attention KV BF16 unless named):
  fp; s4_ing / s3_ing / s2_ing = state quantized to 4 / 3 / 2 bits at every 64-token prefill chunk boundary AND after
  every decode step (ingestion writeback); s3_dec = 3-bit, decode-only writeback after an FP prefill (E-0047's regime);
  kv2 = KIVI 2-bit (G=R=32) on the full-attention layers only.
- Scorer: results/per_unit.jsonl {metric: wrong_record, group: <arm>, unit: <prompt id>, value: 0/1, by: {length}};
  also metric malformed (0/1) and correct (0/1) for the descriptive breakdown; scripts/score.py on the decisive cell.
- Breakdown: length (8K / 32K), arm, failure type (correct / wrong_record / splice / malformed), position of the gold record
  (first / middle / last third), and the record the wrong answers name (distance from gold in record order).
- Recorded: per prompt and arm: the generated answer (64 tokens), parsed record id, failure type, gold answer-token
  log-prob and top-5 at the first answer token; per arm and length the per-layer relative state error at the end of
  prefill.
- Sanity test: fp reproduces the stock model's logits (max |d| <= 1e-3 on 4 prompts); 8-bit ingestion writeback on 20
  prompts at 8K gives the fp answers on >= 19/20; s3_dec at 8K within 3 points of fp's wrong-record rate (E-0047 range).
- Threshold basis: G-0164's revive_if (>= 10% excess); at n = 200 paired prompts the SE of a paired rate difference is
  <= 0.025 near 0.10, so 0.10 is 4 SE above zero; kill below 0.05 = half the bar.
- Budget: <= 6 GPU-h (6 arms x 2 lengths x 200 prompts on a 2B model; smoke first). Executor Opus <= $10.
- Where: local gs15 container 163f1ef530de, GPUs 1 and 6 (one length per GPU), tf5 stack.
- Actions: win (decisive cell >= 0.10 excess) -> C-0145 revived: its decisive prereg (address-layer vs matched control at
  this regime; producer-vs-KV bytes question as a separate arm) on Qwen3.5-2B; also a hybrid wrong-record term for the
  T-4 allocation score. Kill (< 0.05) -> G-0164 stands with the ingestion route closed at 3-bit / 32K (the descriptive
  cells say whether 2-bit or 8K differ; a different cell is a new candidate, not a revival).

```predictions
- {role: win, metric: wrong_record, group: s3_ing, vs: fp, direction: above, threshold: 0.10}
- {role: kill, metric: wrong_record, group: s3_ing, vs: fp, direction: below, threshold: 0.05}
```

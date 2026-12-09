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
  one record's value; generator seed 57057, prompt hashes checked: zero overlap with E-0047's seeds; E-0047's
  adjective / animal lists are extended so that the 2B tokenizer leaves >= 64 distinct single-token words in each, and
  a locked manifest of the 400 prompts is written with 64 records each and the gold value present). Answer rule
  (locked): newline is an actual generation stop in every arm (stop tokens: EOS and any token containing a newline),
  and the scored answer is exactly what was generated up to that stop or the 64-token cap; after stripping allowed punctuation / whitespace the
  COMPLETE answer must equal one record value: equal to gold -> correct; equal to another record's value ->
  wrong_record = 1; anything else (incl. a value followed by more text or a second record) -> malformed. 200 prompts per length, the same
  prompts in every arm.
- Units per arm: 200
- Pairing: paired
- Arms (per length 8K and 32K; state groups as in E-0047; conv state BF16; weights and attention KV BF16 unless named):
  fp; s4_ing / s3_ing / s2_ing = state quantized to 4 / 3 / 2 bits at every 64-token prefill chunk boundary AND after
  every decode step (ingestion writeback); s3_dec = 3-bit, decode-only writeback after an FP prefill (E-0047's regime);
  kv2 = KIVI 2-bit (G=R=32) on the full-attention layers only.
- Scorer: results/per_unit.jsonl {metric: wrong_record_32k | wrong_record_8k | malformed_<len> | correct_<len>, group:
  <arm>, unit: <prompt id>, value: 0/1}: the decisive metric wrong_record_32k has its own name so score.py's rows
  select the 32K cell. Strict cutoffs sit between attainable counts at n = 200 paired prompts: win above 0.0975 (>= 20
  net excess), kill below 0.0475 (<= 9). Decision (verdict of record: code/aggregate.py -> results/registered_verdict.json, paired
  bootstrap over prompts in manifest order, numpy default_rng(57001), 10,000 draws, net-event COUNTS out of 200 per draw;
  endpoints = the 250th and 9,750th values of the sorted draws counting from one, no interpolation): WIN only if observed net >= 20 AND
  the lower 2.5% endpoint >= 11; KILL only if observed net <= 9 AND the upper 97.5% endpoint <= 19; otherwise HOLD.
  score.py's point rows are kept beside it.
- Other cells (descriptive for the primary verdict, but they count for G-0164): only STATE arms (s2_ing, s3_ing,
  s4_ing, s3_dec) at either length can revive: a state cell with observed net >= 20 and lower endpoint >= 11 reopens
  C-0145 for confirmation in that named regime; a state cell closes only with net <= 9 and upper endpoint <= 19. kv2
  is reported against FP as a comparator only (state BF16: its errors are not state-induced events); if only kv2
  qualifies, C-0145 stays parked.
- Ingestion increment (reported, not a verdict row): paired s3_ing minus s3_dec at 32K (identical chunking, question
  processing and decode in both arms; only the prefill writeback differs) = what ingestion writeback adds. A WIN
  revives C-0145 for event availability whatever this increment is; adopting any allocation-score term waits for the
  address-vs-control test.
- Breakdown: length (8K / 32K), arm, failure type (correct / wrong_record / splice / malformed), position of the gold record
  (first / middle / last third), and the record the wrong answers name (distance from gold in record order).
- Recorded: per prompt and arm: the generated answer (64 tokens), parsed record id, failure type, gold answer-token
  log-prob and top-5 at the first answer token; per arm and length the per-layer relative state error at the end of
  prefill.
- Sanity test: fp reproduces the stock model's logits (max |d| <= 1e-3 on 4 prompts); 8-bit ingestion writeback on 20
  prompts at 8K gives the fp answers on >= 19/20; s3_dec matches the inherited E-0047 snapshot-and-step implementation
  on identical 2B inputs (state and logits equal under matched calls on 4 prompts); its wrong-record rate is a result,
  not a gate. Answer-rule fixtures: an exact distractor value -> wrong_record; the same value followed by a second
  record -> malformed; gold with trailing period -> correct.
- Threshold basis: G-0164's revive_if (>= 10% excess); at n = 200 paired prompts the SE of a paired rate difference is
  <= 0.025 near 0.10, so 0.10 is 4 SE above zero; kill below 0.05 = half the bar.
- Budget: <= 6 GPU-h (6 arms x 2 lengths x 200 prompts on a 2B model; smoke first). Executor Opus <= $10.
- Where: local gs15 container 163f1ef530de, GPUs 1 and 6 (one length per GPU), tf5 stack.
- Actions: WIN (or another qualifying cell) -> C-0145 revived in that regime: first carry it to Qwen3.5-4B development
  prompts to establish event availability there, then lock the decisive address-layer vs matched-control contrast; the s3_ing - s3_dec increment says whether the
  decisive prereg needs the ingestion regime. every state cell follows its own registered decision whatever the primary verdict: a qualifying cell (net >= 20,
  lower endpoint >= 11) revives C-0145 in that regime; a cell closes only with net <= 9 and upper endpoint <= 19; all
  other cells stay open (HOLD). G-0164 stands only for the closed cells.

```predictions
- {role: win, metric: wrong_record_32k, group: s3_ing, vs: fp, direction: above, threshold: 0.0975}
- {role: kill, metric: wrong_record_32k, group: s3_ing, vs: fp, direction: below, threshold: 0.0475}
```
- Review 1 issues 1-5: accepted — extended word lists and a locked 64-record manifest; decisive metric named
  wrong_record_32k with strict cutoffs between attainable counts (0.0975 / 0.0475); ingestion increment (s3_ing -
  s3_dec) reported, no score-term adoption from this feasibility; a locked whole-answer rule with fixtures; s3_dec
  validated against E-0047's implementation instead of a rate gate.
- Revision 1: 2026-12-09 02:4x, the review 1 fixes as the reviewer wrote them (before any data).
- Review 2 issues 1-4: accepted — any qualifying cell reopens C-0145 in its named regime, only ruled-out cells close;
  WIN / KILL also need the paired interval to exclude the opposite region (else HOLD); newline is a generation stop
  in every arm and the answer is scored as generated; a WIN goes to 4B development prompts before the decisive 4B lock.
- Revision 2: 2026-12-09 02:4x, the review 2 fixes as the reviewer wrote them (before any data).
- Review 3 issues 1-2: accepted — revival limited to state arms (kv2 a comparator only); interval rules in net-event
  counts (lower endpoint >= 11 / upper <= 19) with observed-count gates 20 / 9, computed by aggregate.py.
- Revision 3: 2026-12-09 02:4x, the review 3 fixes as the reviewer wrote them (before any data).
- Review 4 issues 1-2: accepted — Actions use each state cell's registered decision (revive / close / open); the
  bootstrap convention is locked (manifest order, seed 57001, 250th / 9,750th order statistics on integer counts).
- Revision 4: 2026-12-09 02:4x, the review 4 fixes as the reviewer wrote them (before any data).
- Reviewed: review_5, sha256 52bb93a65a55e956998c039028795c34027b237467378c81af3077e6c42cf9c2

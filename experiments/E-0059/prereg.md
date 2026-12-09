# E-0059 — Feasibility: pre-attention spike writers vs output-Fisher weight restore for hybrid retrieval (C-0150, T-4 x T-1)

- Id: E-0059
- Gap: arXiv:2608.12149 finds massive-activation spikes written by the layer just before each full-attention layer of hybrid
  linear-attention LLMs (sink alignment 99.4-100%; deleting the top-4 spike coordinates cuts retrieval most) but studies no
  quantization; Super Weight (arXiv:2411.07191) shows spike-writing weights must stay precise in dense models. Nobody has
  measured, on a gated GDN hybrid under a weight byte cap, whether the bytes that buy retrieval are the pre-attention spike
  writers, and whether an output-Fisher restore (the deciding rival, Claude gate) already finds them.
- Parent: C-0150 (PARK, scouts/261209-0358-kyJB K1: codex PARK/moderate, claude PARK/moderate); context C-0149 / E-0058
  (running), G-0168 (E-0056: W_q/W_k vs cache tie on Qwen3-8B), E-0054 (2B NIAH 16K KV2 0.66 vs 4B 0.96)
- Premises: none from records (every number this check needs is measured here)
- Strongest comparator: equal-byte output-Fisher restore (empirical Fisher of the answer-token log-likelihood, summed per
  output row, rows ranked and restored to 8-bit until the byte budget is spent); tested in the later prereg, here only built
  and smoke-measured
- Estimand: feasibility only — counts and attainable precision, no result on the question
- Hypothesis: none tested (feasibility)
- Rival mechanism: none tested (feasibility)
- Code change: new (experiments/E-0059/code); reuse the E-0047 hybrid stack in /SSD/actquant_rloop/work/search_tf5 (weight RTN
  per linear, group 128) and the E-0057 / E-0058 generator code (experiments/E-0057/code: record lookup with whole-record
  answers, locked answer rule, newline / EOS stops, batch-1 prefill) read-only; RULER-style MK-NIAH 16K generator new or from
  the stack if present
- Inputs: Qwen3.5-2B at /SSD/huggingface/Qwen/Qwen3.5-2B; development prompts only (seeded, never reused as verdict items:
  write the seeds used to results/dev_seeds.json so the later prereg draws fresh ones)
- Units: one prompt (MK-NIAH 16K item, or E-0057-style record lookup at 8K)
- Units per arm: 100 MK-NIAH 16K + 100 record-lookup 8K per arm (development); spike / Fisher statistics on 32 prompts
- Pairing: paired (same prompts across arms)
- Arms (all weights RTN group 128; embeddings / LM head stay BF16; KV and recurrent state BF16 so only weights vary):
  - ref: every linear 8-bit;
  - base3: every linear 3-bit; base2: every linear 2-bit (only if base3's gap is < 10 pp);
  - spike: base + 8-bit restore of the spike-writing tensors located in step (2) (out_proj and / or MLP down_proj of the
    layer(s) just before each full-attention layer, whichever writes the spike);
  - fisher: base + 8-bit restore of the top output-Fisher rows at exactly the spike arm's bytes;
  - rand: base + 8-bit restore of the same tensor type in position-matched random non-pre-attention GDN layers (1 draw), equal bytes.
- Scorer: exact match of the extracted value (MK-NIAH) and whole-record exact match + wrong_record flag (lookup), the
  E-0057 locked answer rule; plus GSM8K-free (no reasoning task in this check)
- Breakdown: task (MK-NIAH 16K / lookup 8K), arm, layer (for spike stats), needle depth decile
- Recorded: (1) model layout: layer types in order, which layers are full attention, gated-attention output gate present;
  (2) per layer, residual-stream top-4 |activation| coordinates and magnitudes at the input of every full-attention layer,
  the tensor whose output writes them (out_proj vs down_proj, by ablation of each contribution on 32 prompts), and the
  attention mass on the sink token per full-attention layer, in ref and base3; (3) per arm accuracy, wrong-record rate and
  resident weight bytes; (4) the base-to-ref gap and its paired discordant counts; (5) discordant pairs spike-vs-fisher,
  spike-vs-rand, and the overlap (Jaccard) of the rows Fisher selects with the spike-writer rows; (6) seconds per item and
  Fisher computation cost
- Sanity test: ref vs BF16 accuracy within 3 pp on the 100 MK-NIAH items; BF16-restore of ALL linears in base3 reproduces
  BF16 logits (max |d| <= 1e-3 on 4 prompts); byte accounting: spike / fisher / rand resident bytes equal within one group
- Threshold basis: the later prereg needs a base-to-ref retrieval gap >= 10 pp and >= ~40 discordant spike-vs-fisher pairs
  over a feasible verdict n (projected from the 100-item discordance rate) for a recovery-difference SE <= 0.05
- Budget: 6 GPU-h; executor $10
- Where: local gs15 container 163f1ef530de, GPUs 0 and 2 (one job each, or one GPU if sequential is faster to code)
- Actions: holds (layout verified; spike present at the input of the attention layers in BF16 and distorted by base3; gap >= 10
  pp at base3 or base2; Fisher overlap with the spike writers < 0.8 so the two arms differ) -> decisive prereg for C-0150 with
  the Fisher rival (review); fails -> record which fact fails; C-0150 stays parked with that reason (no spike / no gap / Fisher
  already selects the writers: then the question reduces to "Fisher finds them", recorded)
- Report (feasibility, no predictions): items (1)-(6) above, per task and depth decile; the projected verdict n and GPU-h of
  the decisive run
- Code change type: feasibility (no predictions block: no review / audit of a verdict; the decisive prereg is reviewed)

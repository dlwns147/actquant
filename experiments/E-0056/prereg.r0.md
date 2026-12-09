# E-0056 — Head-local W_q/W_k restore vs head-matched key cache on copy divergences (C-0148)

- Id: E-0056
- Gap: whether exact-copy failures under joint W+KV quantization enter through the W_q/W_k weights of a few
  retrieval / induction heads or through those heads' cached keys is untested: head-level KV methods (HeadKV
  arXiv:2410.19258, TurboAttention arXiv:2412.08585) and channel methods (ChanMix, KVTuner arXiv:2502.04420) protect
  the cache; induction-head ablation (arXiv:2604.01094) localizes recall to ~10-50 heads but under no quantization.
- Parent: C-0144 / E-0044 (refuted, G-0167): restoring two byte-matched key-cache subspaces recovered <= 0.264 (upper
  95%) of 301 copy divergences, while ALL W_q/W_k at FP16 recovered 0.60-0.67 and the full FP16 key cache 0.52-0.56.
  E-0044 never restored weights or cache per head, so it cannot say whether the weight effect is head-local.
- Premises: E-0044 (audit_2 pass): 301 eligible events in 1,000 fresh prompts over the same 10 allocations (rate ~0.30
  -> ~300 events from 1,000 new prompts); full W_q/W_k restore 0.627, full key cache 0.537 (pooled, descriptive rows).
- Strongest comparator: the head-matched FP16 key cache (HeadKV-style: no quantization and no ThinK pruning of the
  cached keys of the KV heads that the selected query heads read), run here as arm kc16. Channel-level key protection
  (ChanMix-style) is not rerun: E-0044 measured byte-matched channel restores at union 0.217, below kc16's expected
  range; its superiority stays unresolved only against a channel arm stronger than E-0044's.
- Estimand: paired difference in first-divergence recovery, W_q+W_k FP16 restore of the top-16 FP16-identified
  retrieval heads minus FP16 key cache of the same heads, on fresh copy-divergence events.
- Hypothesis: copy errors come from weight rounding in W_q/W_k of a few retrieval heads, which shrinks the
  gold-vs-near-duplicate attention margin before any key is stored: restoring those heads' weights (qk16) recovers
  >= 0.45 of divergences and >= 0.15 more than both their FP16 key cache (kc16) and a random head set (rnd16).
- Rival mechanism: (a) key-cache account (KVTuner / HeadKV / ChanMix): the stored-key error of those heads is what
  matters, so kc16 >= qk16 (W_k error reaches stored keys, so k16 ~ kc16 and q16 ~ 0). (b) distributed account: the
  weight effect is spread over many heads, so qk16 ~ rnd16 and both << full_qk.
- Code change: small         # reuse E-0044's generation, divergence detection, replay and scoring; add head-level
                              # weight and cache restore arms and FP16 head identification (Opus: GQA row splicing)
- Inputs: experiments/E-0044/code/* (gen.py, panel.py, common.py, heads.py, replay scorer), the E-0044 tf5 tree
  (E0044_SEARCH = /SSD/actquant_rloop/E-0044/nas/actquant/search_tf5), the same 10 E-0022 band-uniform allocations
  E-0044 used (5 per budget, 5.155 / 5.762 GiB; no knapsack-derived config), Qwen3-8B, the json_kv generator.
- Units: one copy-divergence event = one fresh synthetic 16K json_kv prompt (new generator seed 56056, prompt hashes
  checked: zero overlap with E-0022 / E-0029 / E-0044) under one allocation whose output shares a >= 4-character
  correct prefix with gold and then differs (E-0044's eligibility and scored-step rules unchanged). 10 allocations x
  100 new prompts each; every eligible event is scored in every arm (no panel subsampling).
- Units per arm: 250
- Pairing: paired (every arm on every event, same replay prefix)
- Arms (per event; recovery = E-0044's rule: the argmax from the exact replay prefix agrees with gold through the
  original wrong-character position):
  - r0: no restore (must reproduce the wrong token).
  - qk16: FP16 W_q rows of the 16 selected query heads + FP16 W_k rows of the KV heads they read (union).
  - q16: the W_q part only. k16: the W_k part only (keys recomputed, then cached with the allocation's KV compression).
  - kc16: FP16 key cache (no quantization, no ThinK pruning) for the same KV heads; weights stay quantized.
  - rnd16: as qk16 for 16 query heads drawn uniformly (seed 56) from heads outside the top 64, rejected until the
    number of distinct KV heads equals qk16's.
  - full_qk: every W_q / W_k at FP16 (E-0044's r2; reference).
  Restored weights are the FP16 weights in the same AWQ-scaled basis as the quantized model (the AWQ scale tuple,
  folded norms and all other layers unchanged); only rounding is removed (G-0144 confound).
- Head selection (before any verdict prompt is generated, written to results/heads.json and hashed into smoke.md):
  retrieval score (Wu et al. 2024 copy-paste attention: fraction of copied value tokens whose argmax attention
  points at the source token) of every query head of the FP16 model on 50 separate json_kv prompts (seed 56001);
  top 16 by score.
- Scorer: results/per_unit.jsonl {metric: recovery, group: <arm>, unit: <event id>, value: 0/1, by: {budget,
  allocation, divergence_type}} scored by scripts/score.py (paired by unit). Events are independent (one per prompt).
- Breakdown: budget (5.155 / 5.762), allocation (10), divergence type (splice / near_miss / other), q16 vs k16.
- Recorded: per event and arm: gold token log-prob, top-5 tokens with log-probs at the scored step, top-2 margin; per
  event: the attention logit margin gold-source vs best same-offset distractor in each of the 16 heads (r0, qk16, kc16);
  per prompt: the full output and token count; results/heads.json (scores of all heads, top 64, the random draw).
- Sanity test: r0 reproduces the generated token in >= 99% of events; full_qk recovery within 0.10 of E-0044's 0.627;
  the FP16 model gives 0 divergences on 20 prompts; qk16 with all heads selected equals full_qk on 5 events.
- Threshold basis: n ~ 300 events -> SE of a paired recovery difference <= 0.04; 0.15 is ~4 SE and the smallest gap
  that would move bytes from cache bits to weight bits in an allocator; 0.45 = most of full_qk's 0.63 recovered by
  < 2% of heads (localization as in 2604.01094); kill 0.05 = ~1 SE above random, i.e. no localization.
- Budget: <= 8 GPU-h (1,000 16K generations + 7 replay arms on ~300 events + head scoring; smoke first). Executor
  Opus <= $10.
- Where: local gs15 container 163f1ef530de, GPUs 2 and 5 (CUDA_VISIBLE_DEVICES; one budget per GPU), tf5 stack; every
  event's arms run in one job.
- Actions: win -> C-0148 supported for copy: next a per-configuration head-margin score (those heads' gold-vs-distractor
  attention margin) ranked against json_kv accuracy over the allocation pool vs key-cache error (T-1 copy score), then
  an allocator that spends bytes on those heads' W_q/W_k vs knapsack; kill (qk16 ~ rnd16) -> the weight effect is
  distributed: no head-local copy score, the copy term stays whole-layer W_q/W_k error; kill (kc16 >= qk16) -> the
  head-level cache account holds: the copy score is those heads' key error (HeadKV-style), weight bits are not the lever.

```predictions
- {role: win, metric: recovery, group: qk16, vs: kc16, direction: above, threshold: 0.15}
- {role: win, metric: recovery, group: qk16, vs: rnd16, direction: above, threshold: 0.15}
- {role: win, metric: recovery, group: qk16, direction: above, threshold: 0.45}
- {role: kill, metric: recovery, group: qk16, vs: rnd16, direction: below, threshold: 0.05}
- {role: kill, metric: recovery, group: qk16, vs: kc16, direction: below, threshold: 0.0}
```

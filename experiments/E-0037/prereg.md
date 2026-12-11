# Preregistration — Transferred query moments versus the same document's full-prompt mask (C-0124)

**In plain words:** ThinK picks pruned key channels from the last 32 prompt queries. A mask from all the document's own prompt queries costs nothing extra at decode start. We test whether a mask built from other documents' query statistics beats that full-prompt mask on later queries, and whether it changes which bit-and-depth option wins under a common byte cap.

- Type: discriminative
- Target claims: C-0124
- Code change: new (own file; independent of the other T18 probe)
- Depends on: none
- Size: 16 gov_report documents (at least 8,256 tokens, shuffle seed 1), 36 layers, 64 continuation queries per document. Transferred moments for documents 8-15 come from documents 0-7. For calibration documents they come from the other seven (leave-one-out). The statistic is a median over 36 layers; per-layer ratio noise is expected at a few percent [SPEC], so the 1.08 and 1.03 thresholds are separated by about 2 SE of that median. A 1,000-resample paired document bootstrap gives the interval.
- Inputs (existence NOT verified from this shell; the one-item run lists each first, and a miss means outcome I): the same five paths and the modeled byte function as the other probe.
- Start from: `tests/rot_layer_probe.py`; new file `tests/rloop/thinkq_mask_probe.py` with the same decode replay as the other probe.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/thinkq_mask_probe.py --n_doc 1 --layers 0 17 35 --parity --out save/rloop/T18_mask_onecheck.npz"`
- Expected fields: per (doc, layer, kbits ∈ {2,3,4}, p ∈ {16,32,48,64}, source ∈ {window, transferred, full}): `err`, `sig`, `bytes`; plus the sanity and parity fields, and the planted-case result.
- Question (one sentence): Does a mask from transferred query statistics lower held-out continuation error and change the chosen option, against the same document's full-prompt mask?

## Machine-readable predictions
```predictions
- claim: C-0124
  role: win
  metric: transfer_vs_full_ratio_cont
  group: p64_k2
  direction: above
  threshold: 1.08
  why: "The full-prompt mask costs at least 8% more continuation error than the transferred mask, so transfer helps beyond using more queries."
- claim: C-0124
  role: win
  metric: switch_gain
  group: transfer_vs_full_cap
  direction: above
  threshold: 0.05
  why: "The transferred source picks a different option that lowers held-out error by at least 5% under the common byte cap."
- claim: C-0124
  role: kill
  metric: transfer_vs_full_ratio_cont
  group: p64_k2
  direction: below
  threshold: 1.03
  why: "The full-prompt mask is as good as the transferred mask, so cross-document transfer adds nothing."
```

## Hypotheses under test & predictions
| Hypothesis | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0124 transfer | ratio at least 1.08 and switch gain at least 5% | ratio at most 1.03 |

## Design
- Manipulated: mask moment source {window, transferred, full} × bits {2,3,4} × depth {16,32,48,64}.
- Controlled: s0le 5.155 weights, FP16 V, rotation, final mask on, sink 8, same key moments and reference.
- Baseline: the full-prompt mask (strongest simple rival, free at decode start). The window ratio is context, since it is what ThinK does.
- Sanity tests (any failure gives outcome I): (a) 16-bit, p = 0 gives err ≤ 1e-6 × sig; (b) parity as in the other probe; (c) a planted case with 8 channels and 2-of-8 pruning, where the best mask is found by enumerating all admissible masks and the scorer must choose it.

## Metrics
- Primary: `transfer_vs_full_ratio_cont` (median over layers at p = 64, 2 bits) and `switch_gain`.
- Secondary: window-to-transferred and window-to-full ratios, the ratios at 3 and 4 bits, and the copy-query ratio (graveyard G-0004 says copy-only gains do not transfer).

## Decision rule
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Ratio ≥ 1.08 and switch gain ≥ 0.05 | Transfer changes a decision beyond window length | C-0124 supported (at the gate) | P: transferred-query pricing on fresh items against knapsack and grid |
| Ratio ≥ 1.08, switch gain < 0.05 | Attention-level gain with no allocation change | none | P: decide whether a search move is worth testing |
| Ratio ≤ 1.03 | Full-prompt moments suffice | C-0124 refuted | Read with the other probe; if both miss, close these follow-ups |
| Between, or a sanity failure | Inconclusive | none | D: more documents or 16K context |

## Budget
- Max GPU-hours: 3 (L40S; expected about 1.5). Max wall-clock: 6 h including queue.

## Pseudocode
```
ev, mod, parity as in the other probe
pass 1: per-layer per-KV-head query second moments Mq[doc] over decode-position queries
for doc in docs(16, len>=8256, seed=1):
  Mq_t = pool(Mq[other docs in the calibration or evaluation split]); Mq_f = mean(q[:8192]**2); Mq_w = mean(q[8160:8192]**2)
  for src, b, p: m = think_mask(K_old, Mq_src, p); replay cache; err over t in 8192..8255
freeze the best feasible option per source on docs 0-7 (leave-one-out moments); score on docs 8-15
ratios, switch_gain, bootstrap, sanity (a)-(c)
```

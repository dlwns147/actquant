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
  cached keys of the KV heads that the selected query heads read), run here as arm kcG. Channel-level key protection
  (ChanMix-style) is not rerun: E-0044 measured byte-matched channel restores at union 0.217, below kcG's expected
  range; its superiority stays unresolved only against a channel arm stronger than E-0044's.
- Estimand: paired difference in first-divergence recovery, W_q+W_k FP16 restore of the 16 heads chosen by the CAPPED
  selector (FP16 retrieval score, at most 4 of 8 KV groups per layer) minus FP16 key cache of their KV groups, on fresh
  copy-divergence events. Scope: every selector conclusion is about this capped procedure; the uncapped top 16 is
  frozen first in heads.json with the number of heads the cap replaced; when the cap changed membership, the uncapped
  selector stays open (no action on it).
- Hypothesis: copy errors come from weight rounding in W_q/W_k of a few retrieval heads, which shrinks the
  gold-vs-near-duplicate attention margin before any key is stored: restoring those heads' weights (qkS) recovers
  >= 0.45 of divergences and >= 0.15 more than both their FP16 key cache (kcG) and a random head set (qkR).
- Rival mechanism: (a) key-cache account (KVTuner / HeadKV / ChanMix): the stored-key error of those heads is what
  matters, so kcG >= qkS (W_k error reaches stored keys, so kG ~ kcG and qkS ~ kG). (b) distributed account: the
  weight effect is spread over many heads, so qkS ~ qkR and both << full_qk.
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
  original wrong-character position). Notation: S = the 16 selected query heads, G = the KV groups they read (|G| <= 16),
  R = a random set of KV groups and R_q = random query heads inside R (below).
  - r0: no restore (must reproduce the wrong token).
  - qkS: FP16 W_q rows of S + FP16 W_k rows of G.
  - kG: FP16 W_k rows of G only (keys recomputed, then cached with the allocation's KV compression).
  - kcG: FP16 key cache (no quantization, no ThinK pruning) for G; weights stay quantized.
  - kR: FP16 W_k rows of R only.
  - qkR: FP16 W_q rows of R_q + FP16 W_k rows of R.
  - full_qk: every W_q / W_k at FP16 (E-0044's r2; reference).
  Restored weights are the FP16 weights in the same AWQ-scaled basis as the quantized model (the AWQ scale tuple,
  folded norms and all other layers unchanged); only rounding is removed (G-0144 confound).
- Head selection (before any verdict prompt is generated; results/heads.json hashed into smoke.md): retrieval score
  (Wu et al. 2024 copy-paste attention: fraction of copied value tokens whose argmax attention points at the source
  token) of every query head of the FP16 model on 50 separate json_kv prompts (seed 56001); S = the top 16 by score
  under the cap "at most 4 of a layer's 8 KV groups in G" (a head that would add a 5th group of its layer is skipped
  for the next). R: drawn ONCE PER PROMPT (seed 56 + prompt index, all draws frozen in heads.json before
  generation; kR and qkR of a prompt use the same draw): in every layer with g selected groups, g groups from that
  layer's unselected groups (always possible under the cap, disjoint from G); R_q: in each drawn group as many query heads as S has in
  the paired selected group (groups paired in drawn order). Feasibility is checked from heads.json before generation.
- Scorer: results/per_unit.jsonl {metric: recovery, group: <arm>, unit: <event id>, value: 0/1, by: {budget,
  allocation, divergence_type}} scored by scripts/score.py (paired by unit). Events are independent (one per prompt).
- Breakdown: budget (5.155 / 5.762), allocation (10), divergence type (splice / near_miss / other), layer of S.
- Recorded: per event: rescue pattern over (qkS, kcG) and over (qkS, kG) = first-only / second-only / both / neither.
  Per event at the scored query, in each head of S: source-minus-best-distractor attention logit difference with (i)
  the recomputed pre-compression keys and (ii) the keys read back from the cache, for r0, kG, qkS and kcG. Per event
  and arm: gold token log-prob, top-5 tokens with log-probs at the scored step, top-2 margin; per prompt: full output
  and token count; results/heads.json (all head scores, S, G, R, R_q).
- Sanity test: r0 reproduces the generated token in >= 99% of events; full_qk recovery within 0.10 of E-0044's 0.627;
  the FP16 model gives 0 divergences on 20 prompts; qkS with every head selected equals full_qk on 5 events.
- Decision rule (verdict of record = results/registered_verdict.json written by code/aggregate.py from per_unit.jsonl;
  scripts/score.py's point-estimate verdict is kept beside it and any difference reported). Tests on paired binary
  recoveries: "dir(A>B)" = exact two-sided McNemar (binomial on the discordant pairs) p < 0.05 with A ahead;
  "CI(A-B)" = 95% Tango score interval of the paired risk difference. Two branches, each judged on its own:
  WIN-query (all): qkS - kcG > 0.15 and dir(qkS>kcG); qkS - qkR > 0.15 and dir(qkS>qkR); qkS > 0.45; dir(qkS>kG)
  (the selected W_q rows add rescues to their own groups' W_k restore).
  WIN-KVgroup (all, whatever qkS does): kG - kcG > 0.15 and dir(kG>kcG); kG - kR > 0.15 and dir(kG>kR); kG > 0.45.
  Verdict: WIN if either branch wins, named by level: KV-group result (WIN-KVgroup) and/or "adding W_q in G helps"
  (WIN-query). WIN-query does NOT establish that the selector chose the right query heads within G (no matched
  within-G query swap is run); query-specific localization stays open. KILL-random (this selector fails):
  CI(qkS - qkR) upper < 0.05 and CI(kG - kR) upper < 0.05. KILL-cache: dir(kcG>qkS) and dir(kcG>kG). Otherwise HOLD.
- Stage attribution (decides which SCORE advances, never the verdict): event margin m = mean over the heads of S of
  the source-minus-best-distractor attention logit difference (frozen). For an arm A in {qkS, kG}, a voting event is
  one A rescues whose readback m crosses from < 0 under r0 to > 0 under A. Decompose m_A,read - m_r0,read = P + C
  (P = pre-compression change, C = change in readback-minus-pre-compression). P suffices if m_r0,read + P > 0; C
  suffices if m_r0,read + C > 0. Unique-P = P suffices and C does not; unique-C = the reverse; both / neither =
  ambiguous. Denominator = ALL rescues of the arm (non-crossing and ambiguous rescues support neither stage):
  unique-P >= 2/3 of all rescues -> the pre-compression margin score advances for that arm; unique-C >= 2/3 -> the
  readback margin score; otherwise none. If the two winning arms point to different stages, each conclusion stays
  arm-specific.
- Threshold basis: n ~ 300 events; SE of a paired difference is sqrt((d - D^2)/n) from the pair's discordance d (up
  to ~0.058 at d ~ 1), hence interval rules above; 0.15 is ~4 SE and the smallest gap
  that would move bytes from cache bits to weight bits in an allocator; 0.45 = most of full_qk's 0.63 recovered by
  < 2% of heads (localization as in 2604.01094); kill 0.05 = ~1 SE above random, i.e. no localization.
- Budget: <= 8 GPU-h (1,000 16K generations + 7 replay arms on ~300 events + head scoring; smoke first). Executor
  Opus <= $10.
- Where: local gs15 container 163f1ef530de, GPUs 2 and 5 (CUDA_VISIBLE_DEVICES; one budget per GPU), tf5 stack; every
  event's arms run in one job.
- Actions (diagnosis only: kcG and qkS / kG are matched on head identity, NOT on resident bytes — kcG costs ~2x at
  16K — so no arm here decides where an allocator spends bytes; that needs a matched-incremental-bytes test):
  WIN -> C-0148 supported for copy at the winning level (KV groups; or W_q added in G); the margin score that the
  stage-attribution rule advances (pre-compression or readback; none if mixed) is next ranked against json_kv
  accuracy over the allocation pool vs key-cache error (T-1 copy score), then a matched-bytes allocation test;
  KILL-random -> this CAPPED FP16 copy-attention selector does not find the heads quantization acts on (localization stays
  open, not a distributed-account result); KILL-cache -> for these groups the cache restore beats both weight
  restores: report the paired rescue patterns; the copy score is those groups' key error (HeadKV-style) for
  diagnosis; the byte question stays open.

```predictions
- {role: win, metric: recovery, group: qkS, vs: kcG, direction: above, threshold: 0.15}
- {role: win, metric: recovery, group: qkS, vs: qkR, direction: above, threshold: 0.15}
- {role: win, metric: recovery, group: qkS, direction: above, threshold: 0.45}
- {role: win, metric: recovery, group: qkS, vs: kG, direction: above, threshold: 0.0}
- {role: kill, metric: recovery, group: qkS, vs: qkR, direction: below, threshold: -0.05}   # point mirror of the query branch only; the registered rules are above
- {role: kill, metric: recovery, group: qkS, vs: kcG, direction: below, threshold: -0.08}   # point mirror; the registered rules are above
```

- Review 1 issues 1-5: accepted — layer-matched random control and a same-KV-group sibling arm (sib16) with a win row
  that the selected queries contribute; random kill limited to the selector; pre-compression vs readback margins
  recorded and the score action tied to them; interval-based kill / hold rules (verdict of record
  registered_verdict.json, point mirrors in the block); no allocation action from head-matched (not byte-matched) arms.
- Revision 1: 2026-12-09 01:5x, the review 1 fixes (before any data).
- Review 2 issues 1-4: accepted — query contribution via dir(qk16>k16) plus the sibling swap, separate WIN-KVgroup
  branch tested on k16 itself; stage attribution by decomposing each rescue's readback change (pre-compression vs
  compression term, 2/3 rule, mixed -> no score); rnd16 always in the same layer, one-for-one sibling swaps with
  unmatched rows identical in both arms; exact McNemar direction tests and Tango score intervals for the margins.
- Revision 2: 2026-12-09 01:5x, the review 2 fixes (before any data).
- Review 3 issues 1-4: accepted — redesigned at the KV-group level: S capped at 4 of 8 groups per layer so a disjoint
  same-layer random group set R always exists; KV-group branch compares kG with kR (W_k alone) and with kcG, judged
  whatever qkS does; the query branch compares qkS with qkR and requires dir(qkS>kG) (no partial sibling swaps:
  sib16 dropped); stage attribution with a frozen event margin, a required readback crossing, strict sufficiency,
  overlapping cases ambiguous.
- Revision 3: 2026-12-09 01:5x, the review 3 fixes (before any data).
- Review 4 issues 1-4: accepted — WIN-query relabelled "adding W_q in G helps" (no query-specific localization
  claim); stage rule over all rescues of the arm; estimand and selector actions restricted to the capped selector
  (uncapped top 16 frozen, left open when the cap changes it); predictions fence restored.
- Revision 4: 2026-12-09 01:5x, the review 4 fixes as the reviewer wrote them.
- Review 5 issue 1: accepted — the random group set is drawn per prompt (frozen before generation, shared by kR and
  qkR of that prompt), so the random contrasts estimate the expected matched-random restore, not one fixed draw.
- Revision 5: 2026-12-09 01:5x, the review 5 fix as the reviewer wrote it.
- Reviewed: review_6, sha256 0bc7280c7a5ea5fbe7667dedefdac6bd07ec90259fc532840c1394afacf716d1

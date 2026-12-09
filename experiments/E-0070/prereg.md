# E-0070 — Does the post-release damage of a layer-0 GDN state error travel through historical attention KV? (C-0154)
Parent: C-0154 (hypothesized; feasibility E-0069). Thesis T-4. Where: gs15, 1 GPU (~8 GPU-h).
Strongest comparators (accounts): decay-lifetime (arXiv:2609.30950 Gramian, arXiv:2610.29545 PACE: error lives only
inside the recurrence), downstream-recurrent carriage (the released error survives in later GDN states, not KV).

## Why
E-0069 (dev, 64 docs, Qwen3.5-2B): layer-0 4-bit RTN state, released at T_r = 1024 (state restored to FP): the excess NLL
persists to the end of its 1024-step window (+0.0153 nats, lo95 +0.008, at 5.8-7.7 effective layer-0 half-lives); a
swap of ONLY the attention KV rows written during the perturbation (all recurrent / conv states kept) removes 0.66
[0.57, 0.76] of the [256, 1024) tail, and the reciprocal swap (perturbed rows into the FP stream) carries 0.56 [0.45, 0.64].
Layers 1-2 and late layer 20 leave no tail. Decision value: if historical KV carries the lasting damage, state-precision
allocators must price the downstream KV exposure of a layer (layer 0 in particular), not its decay half-life; if not,
decay-lifetime pricing stands.

## Units and size
- Fresh documents never used by E-0069: 512 (256 PG-19 test books + 256 FreeLaw from pile-val, disjoint ids; drawn with
  numpy seed 70070 after removing E-0069's 64), each with >= 4096 + 1024 + 5376 tokens.
- Model levels: Qwen3.5-2B (primary, decides); Qwen3.5-4B (secondary, reported per level, same design, 256 docs).
- Protocol: 4096-token FP prefill; teacher-forced decode of 1024 + 5376 = 6400 steps. Perturbation: layer-0 GDN state
  stored at 4-bit RTN (E-0064/E-0069 grid, groups of 128) after every decode step < T_r = 1024; release at T_r (state
  restored to the FP trajectory's state). Weights / KV BF16, other states FP32.
- Clock: h = layer-0 effective median half-life measured on the model (E-0069: 132 tokens on 2B; re-measured on the
  first 32 dev documents of E-0069, not on verdict documents, and frozen before the verdict run).

## Arms (streams per document, lockstep)
fp; pert (l0q4 then release); kvswap (pert, at T_r replace only attention KV rows of steps [0, T_r) by fp's rows, keep
every recurrent / conv state); recip (fp, at T_r replace those rows by pert's rows). No-op splice test (identical NLL)
must pass before scoring.
Secondary arm (reported, not deciding): wpert = layer-0 GDN linears at AWQ+GPTQ W3 g128 (calibrated path, E-0068
pipeline on 2B) during [0, T_r), BF16 after; with its kvswap / recip.

## Primary metric and rule (2B)
Window W = post-release steps [20h, 40h) (2B: [2640, 5280)). Per document: E_x = mean excess NLL of stream x vs fp over W.
- Tail T = mean over docs of E_pert.
- Removed fraction F_rm = 1 - mean(E_kvswap) / mean(E_pert); carried fraction F_car = mean(E_recip) / mean(E_pert).
Paired bootstrap over documents (10,000 resamples, seed 70001, percentile 2.5 / 97.5), ratios computed per resample.
- WIN (historical KV carries the lasting damage): T lo95 > 0 AND F_rm lo95 >= 0.5 AND F_car lo95 >= 0.3.
- KILL-decay (decay-lifetime account): T hi95 < 0.002 nats (no tail at 20-40 half-lives).
- KILL-recurrent (downstream recurrent carriage): T lo95 > 0 AND F_rm hi95 < 0.25.
- otherwise HOLD (report all three per window and per source).
Secondary windows (reported): [2h, 5h), [5h, 10h), [10h, 20h); per source (PG-19 / FreeLaw); 4B level; wpert arm.
The rule is not an additive decomposition (CHARTER §3): F_rm and F_car are reported separately and never summed.

```predictions
- {claim: C-0154, role: win, metric: verdict_win_flag, group: all, direction: above, threshold: 0.5}
- {claim: C-0154, role: kill, metric: verdict_kill_flag, group: all, direction: above, threshold: 0.5}
```

## Hypotheses
- H (C-0154): historical KV rows written while layer 0's state was perturbed carry the lasting damage.
- Rival 1 (decay-lifetime): no tail beyond a few half-lives.
- Rival 2 (downstream recurrence): a tail exists, but swapping KV rows removes little of it.

## Decision rule
| outcome | claim | next |
|---|---|---|
| WIN | C-0154 supported (after audit) | a method prereg: a KV-exposure term in the T-4 state-bit score, vs GGA, PACE and fixed early-layer protection at matched bytes, scored on fresh 4B GSM8K thinking 16K (Q-014) |
| KILL-decay / KILL-recurrent | C-0154 refuted -> graveyard (revive_if as the rule says) | decay- or recurrence-based pricing stands |
| HOLD | stays hypothesized | report per window / source |

## Sanity
No-op splice identical NLL; E-0069's 64 dev documents reproduce its [256, 1024) numbers within SE; fp-vs-fp NLL difference 0.

## Budget
2B: 512 docs x ~42 s (E-0069 projection A) ~ 6 GPU-h; 4B (256 docs) ~ 4 GPU-h; wpert ~ 2 GPU-h. Total <= 14 GPU-h.

## Review log

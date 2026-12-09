# E-0070 — Does the post-release damage of a layer-0 GDN state error travel through historical attention KV? (C-0154)
Parent: C-0154 (hypothesized; feasibility E-0069). Thesis T-4. Where: gs15, 1-2 GPUs (<= 24 GPU-h).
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
- Units are books / documents, one window each (no multiple windows per source document). Frame: PG-19 test + validation
  books and FreeLaw opinions from pile-val, minus E-0069's 64; eligible = >= 4096 + 1024 + max(5376, 40h + 256) tokens.
  The executor inventories eligible ids, freezes a source-balanced panel (up to 200 per source, numpy seed 70070) in
  results/panel.json before any verdict stream runs, and reports the counts. Bootstrap resamples documents (= books).
- Model levels: Qwen3.5-4B DECIDES (charter: verdicts on 4B); Qwen3.5-2B is development / secondary (reported, never
  decides). The 2B dev documents of E-0069 are used to debug and to measure 2B's clock.
- Protocol: 4096-token FP prefill; teacher-forced decode of 1024 + D steps, D = max(5376, 40h + 256) per model.
  Perturbation: layer-0 GDN state stored at 4-bit RTN (E-0064/E-0069 grid, groups of 128) after every decode step
  < T_r = 1024; release at T_r (state restored to the FP trajectory's state). Weights / KV BF16, other states FP32.
- Clock: h = the model's layer-0 effective median half-life (gate plus delta-rule erasure, E-0069 method), measured on
  32 E-0069 dev documents (never verdict documents) and frozen in results/clock.json before the verdict run.

## Arms (streams per document, lockstep)
fp; pert (l0q4 then release); kvswap (pert, at T_r replace only attention KV rows of steps [0, T_r) by fp's rows, keep
every recurrent / conv state); recip (fp, at T_r replace those rows by pert's rows). No-op splice test (identical NLL)
must pass before scoring.
Secondary arm (reported, not deciding): wpert = layer-0 GDN linears at AWQ+GPTQ W3 g128 (calibrated path, E-0068
pipeline) during [0, T_r), BF16 after; with its kvswap / recip.

## Primary metric and rule (4B; applied per source s in {PG-19, FreeLaw})
Window W = post-release steps [20h, 40h). Per document: E_x = mean excess NLL of stream x vs fp over W.
T_s = mean over docs of E_pert; F_rm,s = 1 - mean(E_kvswap) / mean(E_pert); F_car,s = mean(E_recip) / mean(E_pert).
Paired bootstrap over documents within source (10,000 resamples, seed 70001, percentile 2.5 / 97.5), ratios per resample.
Floor tau = 0.002 nats/token: an explicit decision cost fixed before any verdict data (a tail below it is not worth a
term in the state-bit score at this horizon); not derived from an earlier result. Applies only to [20h, 40h).
Per source:
- CARRIER-KV: T lo95 > tau AND F_rm lo95 >= 0.5 AND F_car lo95 >= 0.3 AND the KV-removable damage
  R_s = mean(E_pert) - mean(E_kvswap) has lo95 > tau (repairing historical KV saves more than the decision cost).
- NO-TAIL (decay-lifetime at this horizon): T hi95 < tau.
- CARRIER-RECURRENT: T lo95 > tau AND F_rm hi95 < 0.25 AND F_car hi95 < 0.25.
- REDUNDANT: T lo95 > tau AND F_rm hi95 < 0.25 AND F_car lo95 >= 0.3 (historical KV sufficient but not necessary).
- otherwise UNRESOLVED.
Claim verdict (4B): WIN = CARRIER-KV on both sources; KILL = NO-TAIL on both, or CARRIER-RECURRENT on both; anything
else (including discordant sources, which are registered as such) = HOLD, scoped per source.
F_rm and F_car are reported separately and never summed (CHARTER §3).
Secondary (reported): windows [2h,5h), [5h,10h), [10h,20h); the 2B level under the same rule; the wpert arm.

```predictions
- {claim: C-0154, role: win, metric: verdict_win_flag, group: all, direction: above, threshold: 0.5}
- {claim: C-0154, role: kill, metric: verdict_kill_flag, group: all, direction: above, threshold: 0.5}
```

## Hypotheses
- H (C-0154, registered form): a priceable (> tau) tail at 20-40 layer-0 half-lives on 4B exists and is carried by the historical KV rows written while layer 0's state was perturbed.
- Rival 1 (decay-lifetime): no tail worth pricing at 20-40 half-lives.
- Rival 2 (downstream recurrence): a tail exists, carried by later GDN states, not by historical KV.

## Decision rule
| outcome (4B) | claim | next |
|---|---|---|
| WIN | C-0154 supported (after audit) | method prereg: a KV-exposure term in the T-4 state-bit score vs GGA, PACE and fixed early-layer protection at matched bytes, fresh 4B GSM8K thinking 16K (Q-014) |
| KILL | C-0154 refuted IN ITS REGISTERED FORM: "a priceable (> tau) KV-mediated tail at 20-40 layer-0 half-lives on 4B" -> graveyard (revive_if: the earlier-window carrier result below, or another model / horizon). A NO-TAIL kill retires only the long-horizon pricing rationale: it says nothing about what carried the damage earlier | decay- or recurrence-based pricing stands for the long horizon; the earlier windows' F_rm / F_car (secondary, [2h,20h)) are recorded in the outcome as the carrier evidence for a separate short-horizon claim if they meet CARRIER-KV |
| HOLD | stays hypothesized | report per source / window; REDUNDANT keeps both paths as candidates |

## Sanity
No-op splice identical NLL; E-0069's 64 dev documents reproduce its [256, 1024) numbers within SE; fp-vs-fp NLL difference 0.

## Budget
4B: up to 400 docs, ~2x the 2B per-step cost (to be measured in the smoke) ~ 12 GPU-h; 2B secondary ~ 5 GPU-h; wpert ~ 3 GPU-h. Total <= 24 GPU-h.

## Review log
- rev 4 (review_3, 1 blocking): CARRIER-KV also needs the absolute KV-removable damage R lo95 > tau.
- rev 3 (review_2, 2 blocking): tau is an explicit decision cost (no derived premise); KILL scoped to the registered long-horizon form, earlier-window carrier evidence recorded for a separate claim.
- rev 2 (review_1, 5 blocking): book-level units and frozen panel; tau floor justified and used for both carrier and kill; per-source rule with REDUNDANT outcome; recurrent kill needs low removal AND low reciprocal carriage; 4B decides, decode horizon max(5376, 40h+256).

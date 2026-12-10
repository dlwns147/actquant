# E-0088 — dense Qwen3-8B W4 recipe for long reasoning: does the project AWQ clipping hurt, and does GPTQ help? (measurement)
kind: measurement (no win / kill predictions). Where: gs15 GPUs 2, 4, 5 (idle); <= 12 GPU-h. Q-019 stage-2 prerequisite (Q-020).

## Why
E-0086 (audit: measurement verified) on hybrid Qwen3.5-4B, 16K thinking: AWQ scale only .820 = AWQ+GPTQ .807 = BF16 .827,
AWQ + the project's asymmetric clipping (q/k not clipped) .723 (clip effect -.097 [-.143,-.050]); short answers showed
no penalty. The dense Qwen3-8B AWQ table, used by every dense result and by E-0085, clips the same way and has no GPTQ.
Q-020 sets the stage-2 weight recipe to AWQ-only for both models; the audit left dense clipping fitness unresolved.
Stage 2 needs a dense W4 base that is close to fp16 on long reasoning before any allocation is compared on top of it.

## Arms (Qwen3-8B, 4 bits, group 128 asymmetric, E-0085's runner, items, sampler and seeds)
Common build path: the project's dense AWQ table build, run so that with clipping on it reproduces the historical
clipped W4 weights (max abs diff reported; required ~0 before launch); the arms reuse those same pre-clipping scales.
1. awq-only + KV4 (KIVI as E-0085): clipping step off, nothing else changed.
2. awq-gptq + KV4: the same scales, then GPTQ (E-0068's hybrid W4 recipe, same pileval calibration; the conclusion is
   about this recipe, not GPTQ calibrated on reasoning data).
3. awq-only + KV16: weight-only gap to the 16-bit reference.
4. Conditional clipping control: every effective weight tensor of the rebuilt clip-on build, loaded through the
   evaluation path, is compared with the historical table (coverage and max difference reported). Unless all are
   exactly equal, a fourth arm, the rebuilt clip-on + KV4, runs on the same items; "removing clipping" is then awq-only - rebuilt clip-on, and the historical
   table stays only as the deployed candidate "clipped". The reproduction result is reported before launch. If no matched clip-on build
   can be produced, the deployed-recipe comparison is reported and clipping attribution is "unresolved".
References reused from E-0085 on the same items and seeds: "fp16" (bfloat16 weights, 16-bit KV; called BF16 below);
W4 + KV4 with the historical clipped table ("clipped"). The decision is applied only when both reference arms cover all
100 items (finalize checks item ids, prompt tokens, cap and seeds; a missing row is re-run with E-0085's runner).
One build per recipe (said so).

## Endpoint
E-0085 endpoint 1 only: its 100 MATH test problems (outside MATH-500 and E-0078), thinking, 16K cap. Development items:
nothing here is a verdict on a method. Also wikitext NLL per build (sanity, as E-0086).

## Report
Contrasts are named as differences between builds: "removing clipping" = awq-only - clipped (both KV4); "adding GPTQ" =
awq-gptq - awq-only (both KV4); "weight-only gap" = awq-only KV16 - BF16; "KV4 cost on awq-only" = KV4 - KV16.
Per arm: accuracy, cap rate, tokens mean / median, failure types, examples (two clipped-arm failures that awq-only
solves, if any). Paired differences with bootstrap 95% intervals and sign tests: awq-only - clipped (clip effect),
awq-gptq - awq-only (GPTQ effect), each arm - fp16. Seconds per item.

## Use
Counts are correct answers on the same 100 paired items. A KV4 recipe is eligible if (its count - BF16's count) >= -5.
- Provisional stage-2 dense base (development choice, not a fitness claim): the first eligible KV4 recipe in the order
  awq-only, clipped, awq-gptq (awq-only first because Q-020 unifies the recipe across models; clipped second as the
  deployed table). None eligible -> the KV4 recipe with the highest count (ties broken by the same order), and stage 2 reports the gap.
- Fitness claim of the chosen recipe: an interval for p(win) - p(loss) obtained by inverting the unconditional
  paired trinomial test (each tail maximized over the nuisance discordance probability; tables ordered by the signed likelihood-ratio statistic comparing the unrestricted trinomial fit with the fit constrained to the tested difference, ties entering only through the fitted probabilities), two-sided at error .05/3 per
  selectable KV4 recipe; lower bound >= -.05 -> "fit"; upper bound < -.05 -> "unfit";
  otherwise "unresolved at n=100". The prespecified weight-only gap (arm 3 - BF16) uses the same interval at error .05.
- Removing clipping: reported with its interval; a dense clipping claim only if the interval excludes 0, otherwise
  "unresolved at n=100" (a 5-point effect has half-width ~.07 here).
- Review 1 issue 1: accepted — clipped arm in the eligibility order. Issue 2: accepted — arm 3 (awq-only KV16) added;
  KV4 recipes are selected only against each other and BF16 as a joint configuration. Issue 3: accepted — count rule for
  the provisional choice, interval rule for fitness. Issue 4: accepted — common build path reproducing the clipped
  table; complete matched references required.
- Review 2 issue 1: accepted — exact paired interval, simultaneous over the three KV4 recipes. Issue 2: accepted in
  part — no pre-lock probe (it costs a round for a build the executor does first anyway); instead the registered
  conditional arm 4 makes the clipping contrast a same-path contrast whenever reproduction fails. Issue 3: accepted —
  ties broken by the priority order.
- Review 3 issue 1: accepted — unconditional trinomial interval. Issue 2: accepted — all loaded tensors exactly equal
  or arm 4; no matched build -> clipping unresolved.
- Review 4 issue 1: accepted — ordering statistic registered as the reviewer proposed (signed LR). Locked after
  this change; review_5 checks it in parallel with the build (no data before the build ends); a blocking finding there
  means a pre-data revision.

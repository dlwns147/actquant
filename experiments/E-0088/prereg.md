# E-0088 — dense Qwen3-8B W4 recipe for long reasoning: does the project AWQ clipping hurt, and does GPTQ help? (measurement)
kind: measurement (no win / kill predictions). Where: gs15 GPUs 2, 4, 5 (idle); <= 9 GPU-h. Q-019 stage-2 prerequisite (Q-020).

## Why
E-0086 (audit: measurement verified) on hybrid Qwen3.5-4B, 16K thinking: AWQ scale only .820 = AWQ+GPTQ .807 = BF16 .827,
AWQ + the project's asymmetric clipping (q/k not clipped) .723 (clip effect -.097 [-.143,-.050]); short answers showed
no penalty. The dense Qwen3-8B AWQ table, used by every dense result and by E-0085, clips the same way and has no GPTQ.
Q-020 sets the stage-2 weight recipe to AWQ-only for both models; the audit left dense clipping fitness unresolved.
Stage 2 needs a dense W4 base that is close to fp16 on long reasoning before any allocation is compared on top of it.

## Arms (Qwen3-8B, 4 bits, group 128 asymmetric, KIVI KV4 as E-0085, E-0085's runner, items, sampler and seeds)
1. awq-only: AWQ scale search (pileval 128 x 512 as the project table), no clipping, no GPTQ.
2. awq-gptq: the same AWQ scales, then GPTQ (as E-0068's hybrid W4 recipe, same calibration set).
References reused from E-0085 on the same items and seeds: fp16; W4 + KV4 (project table, clipped).
One build per recipe (said so).

## Endpoint
E-0085 endpoint 1 only: its 100 MATH test problems (outside MATH-500 and E-0078), thinking, 16K cap. Development items:
nothing here is a verdict on a method. Also wikitext NLL per build (sanity, as E-0086).

## Report
Per arm: accuracy, cap rate, tokens mean / median, failure types, examples (two clipped-arm failures that awq-only
solves, if any). Paired differences with bootstrap 95% intervals and sign tests: awq-only - clipped (clip effect),
awq-gptq - awq-only (GPTQ effect), each arm - fp16. Seconds per item.

## Use
- awq-only within .05 of fp16 (point estimate) -> stage-2 dense base = awq-only (Q-020 holds for dense).
- Else awq-gptq within .05 of fp16 -> stage-2 dense base = awq-gptq; Q-020 revised for dense.
- Else neither -> stage 2 dense uses W4 + KV16 as the weight-only reference row and reports the W4 gap explicitly.
- The clip effect is reported for the user's question (is actquant clipping fit for long reasoning on dense?); with 100
  items a 5-point effect is not resolvable (half-width ~.07), so a dense clipping claim needs |effect| with its interval
  excluding 0, otherwise "unresolved at n=100".

# E-0078 — C-0159 priced step 2: survivor ceiling of a progressive KV schedule on hard math (feasibility)
kind: feasibility (Q-017; no win / kill predictions; not a result on C-0159). Where: gs15 GPUs 1, 2, 6, 7 (idle); <= 6 GPU-h.

## What it measures (Qwen3.5-4B; weights W4 (E-0068 AWQ+GPTQ), state PACE48, thinking sampled with E-0064's sampler,
## cap 16,384, token-level scorer with MATH boxed answers; problems: 120 MATH test problems of level 4-5 NOT in MATH-500
## (seed 78078), so MATH-500 stays fresh for a verdict)
Arms: KV4 static (KIVI) · KV2 static · progressive KV4 -> KV2 at T_s = 8,192 generated tokens (the cache re-quantized
once to KV2 at the shrink; recent 32-token FP window as KIVI). Same seeds.
1. Accuracy, cap rate, tokens, failure types per arm; paired discordances.
2. Survivor analysis as E-0077: on problems unfinished at T_s in KV4 and KV2 arms, acc(KV4) - acc(KV2) (ceiling) and
   acc(progressive) - acc(KV2) (gain); eligible rate; paired bootstrap intervals. Also T_s = 6K read (post hoc, labelled).
3. Measured peak KV bytes per arm (progressive at its 8K maximum vs KV2 at 16K, incl. scales and the FP window) and the
   T_s at which the progressive peak equals the static KV2 16K peak.
4. Precision: the carrier contrast (text KV4-written vs KV2-written under a KV2 cache) projected half-width at the
   eligible n; cost for 450 problems x 4 cells.

## Decision after it
Ceiling on survivors < 0.08 or projected eligible < 120 of 450 -> C-0159 graveyard. Else a C-0159 prereg with the
carrier contrast if its projected half-width < 0.027 at an affordable n; otherwise the survivor-efficacy question only.

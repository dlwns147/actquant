status: running        # exec_1: built, unit + smoke PASS, production running on gs15 GPUs 5 / 6 / 7 (see ## exec_1)

# Report {id}
<!-- Created at the start of the executor call and updated at every milestone; the PI reads only this page. -->

## Milestones
- [x] code written (code/: vllm111.py = E-0110 vllm110 + arms PK / LSP, run111.py, mem111.py, res111.py, score111.py, test111k / test111k2 / test111.sh / cmp111.py, chain111 / smoke111 / x111 / job111 / env111 / envpk111)
- [x] sanity test: PASS (progressive kernel bitwise = accepted kernel; schedule oracle over 6,000 tokens; t* = 0 / inf and PK(0,0,0) / LSP(0,0,0) token-identical to the static arms)
- [x] smoke: 2 MATH + 2 RULER-8K items per arm through run111 (production settings) and score111 (finalize87 / zebra_score / common106) -> results/gs15/smoke/per_unit.jsonl
- [x] full run launched: E-0111-prod-LS-PK (GPU 5), E-0111-prod-K3S5-LSP (GPU 6), E-0111-prod-K2 (GPU 7)
- [ ] done (results/per_unit.jsonl complete; `python scripts/score.py` output saved as verdict.json)

## Against published work
<!-- PI, at close, from the audit's `published` lines: published vs our value, difference and tolerance,
reproduction status; for settings that cannot be compared, the difference and the claim still open -->

## Calls
<!-- one line per executor call: date · what it did · files changed -->

## Breakdown and outputs
<!-- score.py per-level table (every Breakdown factor); failure types counted in the outputs; 2-3 quoted examples per
arm (a win, a loss) with their signals -->

## Deviations from the prereg
<!-- each: what, registered, ran, does it change what the win / kill rows compare -->

## Problems / what a fix round needs

## Cleanup
<!-- deleted (paths, size); left on purpose (path, why) -->


## exec_1
status (exec_1): **production running** (launched at smoke, D-074; review_1 in parallel). Nothing scored yet. GPU use so far: about 0.4 GPU-h
(memory measurement, unit tests, smoke). Production estimate: about 1 GPU-h per arm, about 5 GPU-h in total, against the 64 GPU-h cap.

### Headline
- **The reservation is fixed from packed engine98x measurements before scoring.** It is in results/reservation.json, derived by code/res111.py
  from results/mem111.json (allocator deltas, E-0111-mem-1).
  - MATH: **R = 144.83 MB per sequence** at T_res = 18,432 (prompt < 2,048 + cap 16,384). KV2+fp32 sets it (144.83); K3S5 is 143.50.
  - **LS L\* = 9,472** total tokens.
  - **PK** (fp32 state + progressive KV, 16 -> 8 -> 4 -> 2 b) moves to the next width after **2,816 / 4,992 / 9,728** tokens.
  - **LSP** (progressive KV + switch) runs 16 -> 8 -> 4 b, switches the state at **7,296**, holds KV4 to 14,208, then 2 b.
  - Every arm's peak is within 1.34 MB (0.9 %) of R.
- **The codec oracle passes.**
  - The progressive kernel equals the accepted fixed-width kernel (vllm98 `_kvq`) **bitwise** at 8 / 4 / 2 b (test111k2).
  - The schedule oracle (test111k) also passes: 3 rows run 6,000 tokens through 7 width transitions. The result is bitwise equal to a reference that applies the
    same schedule with the accepted group kernel, and the counters match exactly (121 due groups, 19 prompt groups, 7 transitions).
- **The end-to-end unit tests pass** (cmp111, 2 MATH items x 1,024 tokens). These pairs are token-identical:
  - LS(t\* = 0) = K3S5
  - LS(t\* = inf) = KV3+fp32
  - PK(0,0,0) = K2
  - LSP(0,0,0; t\* = 0) = K2S5

  The mid-schedule runs diverge only after their switch or transition. LS@600 first differs from KV3+fp32 at generated token 554 / 578, which is the switch point at
  these prompt lengths.

### Reservation (results/reservation.json; MB = 1e6 B)
| contest | T_res | R (binding arm) | K3S5 | KV2+fp32 | PK thresholds (16->8, 8->4, 4->2) | LS L* | LSP (16->8, 8->4, switch, 4->2) |
|---|---|---|---|---|---|---|---|
| MATH | 18,432 | 144.83 (KV2+fp32) | 143.50 | 144.83 | 2,816 / 4,992 / 9,728 | 9,472 | 2,816 / 4,992 / 7,296 / 14,208 |
| RULER 8K | 8,240 | 136.46 (K3S5) | 136.46 | 98.24 | 2,560 / 4,480 / 8,192 | 8,192 | 2,560 / 4,480 / 6,272 / 8,192 |
| RULER 16K | 16,437 | 190.98 (K3S5) | 190.98 | 135.99 | 4,224 / 7,680 / 14,976 | 16,384 | 4,224 / 7,680 / 12,544 / 16,384 |
| RULER 32K | 32,893 | 300.03 (K3S5) | 300.03 | 211.48 | 7,552 / 14,208 / 27,520 | 32,768 | 7,552 / 14,208 / 25,088 / 32,000 |

Measured terms (engine98x, MF 8):
- KV per token 4,608 / 6,656 / 8,704 B at 2 / 3 / 4 b, plus an 8 MiB ring. The fit is exact, and the slices equal `seq_bytes` + 320 B.
- GGA+PW store (codes + aux + PW queue) 9,088,000 B.
- fp32 state 50,331,648 B.
- Per-row decode scratch 2,162,688 B.
- **Conversion workspace 12,089,344 B**: the peak extra allocation of one row's fp32 -> codes encode, largest layer.
- Conv state 1,179,648 B (all arms).

Derived, not measured:
- 8 b: 16,896 B/token, from the packed layout formula 64 (32 b + 8), which reproduces 2 / 3 / 4 b exactly. The engine has no U8 case.
- bf16: 32,768 B/token.

At RULER lengths the K3S5 prompt-end conversion (fp32 state + codes + workspace on top of KV3(prompt)) sets R. LS's L\* therefore falls at or
below most prompt lengths, so **LS = K3S5 on most RULER items** (the switch happens at prompt end). That follows from the rule; it is not a bug.

### Smoke (results/gs15/smoke/per_unit.jsonl; 2 shortest MATH items, k 0, and 2 shortest RULER-8K items per arm)
All 5 arms ran end to end. Every row scored 1.000, with 0 cap hits and 0 switches, as expected on short items (switch behaviour is covered by the unit tests).

### Production (detached; rows -> gs15 /SSD/actquant_rloop/E-0111/prod)
- Units: MATH short200 + e90 items with A0 output < 16,384 (202 below 8K, 73 at 8-16K), plus ZebraLogic items in the same bins (8 + 54), each with
  k = 0 and k = 1 (seed 64000 + idx + k): 674 generations per arm. After that, RULER-hard ru_mk3 / ru_vt / ru_cwe / ru_qa2 at 8K / 16K / 32K, 50 items each, greedy.
- Chains run one arm at a time per GPU:
  - GPU 5: LS, then PK
  - GPU 6: K3S5, then LSP
  - GPU 7: K2

  Each runs MATH+Zebra and then RULER 8K / 16K / 32K. Logs: gs15 /SSD/actquant_rloop/E-0111/logs/chain_<arm>_<contest>.log.
- **To score:** `bash code/x111.sh pull`, then `bash code/x111.sh cpu "python /SSD/actquant_rloop/E-0111/code/score111.py /SSD/actquant_rloop/E-0111/prod"`.
  This writes prod/per_unit.jsonl. The accept_if analysis is not written yet: paired item-clustered bootstrap, a selection-adjusted lower bound against the best of arms 1-3, and the guardrails.

### Deviations from the prereg
1. **The PM-KVQ block allocation and calibration are NOT implemented.** Arms 3 and 5 use a uniform allocation (the same thresholds in all 8 attention
   layers). The accept_if requires "PM-KVQ's eligible progressive, block-allocation and calibration components", so as launched **arms 3 and 5 do
   not yet meet the accept_if**.
   - The kernel already takes per-layer thresholds (E111_PK `T[l]`).
   - Still missing: a per-layer sensitivity calibration (PM-KVQ uses positional-interpolation calibration data) and the budget split. Then a rerun of arms 3 and 5, about 2 GPU-h.
   - A cheap sensitivity probe through this runner does not work: prompt queries see bf16 K/V here, so teacher-forced prefill cannot measure KV-quantization loss. The calibration needs a decode-path or HF harness.
   - Arms 1, 2 and 4 are unaffected. The uniform arm 3 / 5 rows that are now running can be kept as a labelled secondary.
2. The progressive schedule follows PM-KVQ's halving (16 -> 8 -> 4 -> 2 b) with thresholds derived from R, not the candidate's "4->3->2". Width changes
   re-quantize the stored (dequantized) values in place, as E-0078 did. A prompt that ends past a threshold is coded once at that stage's width.
3. new200 is not run. It has no A0 rows on this runner, so its length bins are undefined. Cap-bin items (A0 >= 16,384, 125 MATH + 38 Zebra) are not run either, because
   no endpoint uses them. The 8-16K MATH bin is therefore n = 73 items x 2 samples, as verified in joint108_math7.
4. The reservation charges prompt KV via T_res and counts unused capacity against R. vLLM's transient bf16 prompt KV during prefill is not charged in any arm.
   K3S5's prompt-end conversion is charged like the switch arms' conversion, and this is what makes K3S5 bind R at every RULER length.
5. Seeds are 64000 + idx + k, verbatim from the prereg. Neighbouring items share seeds across k, with different prompts.
6. Every arm prefills the whole prompt in one step (chunked prefill off), unlike exec_17 K/K2, which used chunked prefill. All five arms run in the same harness and batch
   setting, so the contrasts are same-runner.

### Problems / what a fix round needs
- The PM-KVQ block allocation and calibration for arms 3 and 5 (deviation 1).
- The accept_if analysis script.
- If preemptions occur (logged per row), PK / LSP rows re-prefill at the current stage width. Count them before reading.

### Calls
- 2026-12-13 · exec_1 · packed reservation (mem111 / res111), vllm111 PK / LSP arms, run111 / score111, kernel oracle + e2e unit tests, smoke,
  3 production chains · experiments/E-0111/code, results/{mem111,reservation}.json, results/gs15, jobs.jsonl

### Cleanup
- Left on gs15: /SSD/actquant_rloop/E-0111 (code, triton / vllm_cache, test / smoke / prod rows, logs), which production needs. Pulled copy: results/gs15 (1.3 MB).

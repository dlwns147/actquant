status: done        # E-0079-A and E-0079-B2 (both GPU 7, detached). No decision-rule number exists yet.

# Report E-0079
Next step for the PI: when `results/logs/E-0079-B2.log` ends with `EXIT 0` (estimate 03:30 container time, 12-10), read
`results/tables.md` (section "Decision rule") and `results/metrics.json`. B2 waits for A, runs split B and item 4, then
runs `code/analysis.py` itself. If only the analysis failed: `bash code/finalize.sh`. Estimated total 2.9 GPU-h (cap 5).

## Milestones
- [x] code written: code/core.py (KIVI rule, streams, read-only, splice), main.py, analysis.py, traces.py, unit.py
- [x] one layer-score timed first (batch 16, 32-token blocks): incremental 19.4 s, read-only 1.3 s; projected 0.48 GPU-h.
      Token by token (what is now run): about 4 min per 8K stream.
- [x] unit tests (results/smoke/unit.json): 16-bit incremental = FP, no-op row swap = FP, unrounded read-only = FP, and the
      known answer (KV2-written rows stored at 2 b + that run's state = the full KV2 run, H = 1) all bit-identical
- [x] **failed test, acted on**: 32-token blocks vs step by step, 2 traces (limit 1e-3 nats)
- [x] launched: E-0079-A, E-0079-B2
- [ ] done

## Block vs step-by-step (per-trace mean NLL, block - step, nats)
| stream | 2K, trace 1 | 2K, trace 2 | 8K, trace 1 | 8K, trace 2 |
|-|-|-|-|-|
| FP | +.0008 | -.0008 | -.0010 | +.0001 |
| KV2, all layers | +.0015 | +.0055 | +.0037 | +.0021 |
| layer 3 at 2 b | +.0024 | -.0015 | +.0003 | +.0009 |

Blocks of 32 read the same rounded groups by construction. All 4 KV2 differences are positive; the cause was not isolated
(BF16 kernel differences amplified by 2-bit rounding is a guess). All scored streams now run token by token. Differences of
a few 1e-3 nats between streams may therefore be numerical; tables.md also compares batch 16 with batch 2 for KV2.

## Design choices the prereg leaves open (fixed before any scored number)
- Traces: 43 eligible (prompt + output >= 8193 tokens; E-0067 fp, then E-0066 4B sampled for other items), 32 drawn and
  split 16 / 16 with seed 79079 (results/traces.json). Most are unfinished or wrong-answer traces, so this is a
  population of long GSM8K runs, not typical ones.
- Windows: 512 scored tokens after 2048 and after 7680 tokens of history (the 8K window ends at 8192, E-0067's cap).
- Read-only: every attention row stays the FP one, rows written inside the window included; recurrent state evolves freely.
- Picks: split A, 8K window, all 3^8 assignments with sum of bits <= 24, sum of single-layer scores. A 4-bit layer costs
  0, because only b in {2, 3} is scored. This can favour 4 b and is an assumption of both picks.
- H (primary): rows written by the full KV2 run, stored at 4 b, with that run's recurrent state; 4-bit reads in the window.
  Second arm: the same, but written with the recurrent + conv states overwritten after each token by a lockstep FP
  stream's, and FP state at the window start. Its difference from H thus also contains the state carried into the window.
  Side arms: KV2 rows + FP state; clean rows at 4 b (+ FP or KV2 state); clean rows at 2 b.
- "Quarter / half removal" = 1 - (second arm's excess / H arm's excess). Projection: numerators shifted so that the ratio
  equals the target; separated = disjoint 95% bootstrap intervals.

## Calls
- 2026-12-10 exec_1: code, trace split, timing, unit tests, launch. Only files under experiments/E-0079/ written.

## Breakdown and outputs
Pending: results/tables.md (per trace, layer, width, window, source, correctness, repetition, FP margin; token examples),
results/per_unit.jsonl, results/outputs.jsonl, results/raw_{A,B}.npz (per-token NLL, margin, top-1).

## Deviations from the prereg
None known.

## Problems / what a fix round needs
- E-0079-B (status failed, rc 143) was stopped by the executor: beside A it gave no speedup, and 83 of 96 GB were in use
  before the heaviest step. It is replaced by E-0079-B2, which starts after A. B had scored nothing.
- The full-run memory of item 4's clean-state step (two caches) is untested at batch 16 over 8K tokens; A reaches it first.

## Cleanup
Deleted: the analysis dry-run folder in the scratchpad (synthetic arrays), code/__pycache__. Left: all of code/, results/.

## Result (PI, 2026-12-10 03:15 UTC): decision rule NOT met (1 of 5) -> C-0160 to the graveyard, no override
KV2 excess at 8K .0122 [.0094, .0151] < .020; picks differ but the incremental pick is not better on split B; neither
projection separates. Reading clean full-precision rows at 2 b costs .0121, i.e. nearly all of the full KV2 excess;
KV2-written rows stored at 4 b cost .0022. So on fixed text the damage is the 2-bit read, not an inherited history.
Uniform KV3 costs .0015 [.0007, .0022] at 8K, an eighth of KV2; layers 27 and 31 carry most of the KV2 excess.
Population: 32 long GSM8K traces, 24 of them wrong or unfinished.

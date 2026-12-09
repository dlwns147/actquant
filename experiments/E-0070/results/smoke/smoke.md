# E-0070 smoke

**Current code hash (exec_3, launch_2 fix round): `6afec839decbee009b324e0826e3c9c6587f73eb7418e0d5ef9639e795e5f300`.**
The exec_3 smoke GPU runs (E-0070-smoke3-{4b,2b}-{main,w}) ran on launch code_rev `1a7cdeeb4338d813`. After the runs,
only aggregate.py changed: the gate exempts wpert's step-0 excess, which is nonzero by design. run70.py (sha256 4c98d2dc…)
is unchanged since that launch. The smoke check (aggregate + score.py) and the known-answer / unit tests ran on 6afec839….
See "exec_3 re-smoke" at the end. The sections below are from exec_1 / exec_2 and are kept for the audit trail.

(exec_1 header:) 
Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`, in experiments/E-0070), current and the one the
smoke check (aggregate + score.py) ran on: `f0e4aede186acb77877d663ea71b6ffefde0b65d48472540c23483b128d89e51`.
The smoke GPU jobs ran with launch code_rev `1777776482f2eb5f`. Between that and f0e4aede… only these changed:
aggregate.py (it merges the main / w processes), launch.sh, finalize.sh, smoke_check.sh and repro69.py. run70.py is
unchanged since the smoke launch.

Runs (all GPU 3, rc 0): E-0070-smoke-{4b,2b}-{main,w}.
- Units: the 2 dev documents devpg-111137 and devpg-117493. These are pile-val "Gutenberg (PG-19)" documents, outside the
  frame, not E-0069 documents, and their text prefix is in no PG-19 test / validation book.
- Production horizon: D = 5376, S = 6400 decode steps, batch 2.
- No-op splices on (256 steps each). wpert uses the calibrated layer-0 W3 weights.

## Sanity (results/sanity/*.json, results/smoke/metrics.json "sanity")
| check | expected | actual | tolerance |
|---|---|---|---|
| no-op splice, fp snapshot + own KV rows (4B / 2B, 2 docs, 256 steps) | identical NLL | identical, max abs diff 0.0 / 0.0 | exact |
| no-op splice, released pert snapshot + own rows (4B / 2B) | identical NLL | identical, 0.0 / 0.0 | exact |
| fp vs fp: fp of the 'main' process vs fp of the 'w' process (4B / 2B, 6400 steps) | identical | identical (NLL and argmax) | exact |
| pert excess at decode step 0 (reads the FP prefill state) | 0 | 0.0 (4B), 0.0 (2B) | exact |
| splice streams NaN before T_r | all NaN | True | exact |
| E-0069 reproduction: 2B, its 64 dev documents, D = 1024, [256, 1024) excess (results/sanity/repro69.json) | E-0069 pert 0.023553 (SE 0.00287), kvswap 0.007912 (0.00143), recip 0.013060 (0.00221) | 0.023553, 0.007912, 0.013060 (diff 0.0; per-step NLL arrays bit-identical to E-0069 raw, fp too) | within SE |
| E-0069 reproduction no-op splices (32 docs, 256 steps) | identical | identical (0.0) | exact |
| run70.rtn == E-0064 arms.quant/deq, 4 bit (results/sanity/sanity.json) | bit-identical | True | exact |
| 4B layer-0 W3 (awqgptq61 --layers 1) vs layer 0 of E-0068's full W3 run | bit-identical | all 6 linears equal (max abs diff 0.0) | exact |
| label unit tests (results/sanity/test_labels.json: 11 label tables + 7 claim tables: WIN, KILL, KILL with negative T, HOLD x4) | all pass | 18/18 pass | exact |

## Known-answer contrast (results/smoke/known_answer.json; code/known_answer.py through code/aggregate.py)
Synthetic 4B streams: 40 docs per source, h = 59.5, S = 6400. The excess is planted in W20_40 with per-doc noise
demeaned within source. The registered formulas are T = mean E_pert, R = T − mean E_kvswap,
F_rm = 1 − mean E_kvswap / T and F_car = mean E_recip / T.

| case | planted (pert, kvswap, recip) | expected T / R / F_rm / F_car | actual (pg19; freelaw) | expected → actual verdict, flags |
|---|---|---|---|---|
| A | +0.010, +0.003, +0.007 both sources | 0.010 / 0.007 / 0.70 / 0.70 | 0.0100 / 0.0070 / 0.7000 / 0.7000; same | WIN → WIN; win 1, kill 0 |
| B | +0.001, +0.0005, +0.0005 | 0.001 / 0.0005 / 0.50 / 0.50 | 0.0010 / 0.0005 / 0.5000 / 0.5000; same | KILL (NO-PRICE, T hi < tau) → KILL; win 0, kill 1 |
| C | pg19 as A; freelaw −0.001, −0.0005, +0.0005 | freelaw −0.001 / −0.0005 / 0.50 / −0.50 | freelaw −0.0010 / −0.0005 / 0.5000 / −0.5000, carrier none (T lo ≤ 0) | HOLD → HOLD; 0, 0 |

All three pass (tolerance 1e-4 absolute on T / R, 1e-2 on the ratios).

## Production scorer on the smoke
`python scripts/score.py experiments/E-0070 --results results/smoke` (results/smoke/score_out.json):
- verdict hold, problems [], lock_ok true.
- The win row verdict_win_flag (group all) has value 0.0, status not met, n 2.
- The kill row verdict_kill_flag has value 0.0, status not met, n 2.
- The per-level table (model 4b: n 2; source dev_pile_gutenberg: n 2) is filled.
- Notes: "all units have the same value". This is by design: the flag is the claim's verdict, written on every 4B
  document.
- The smoke's claim is HOLD with reason "a registered source is missing": the dev documents are from neither
  registered source.

## Smoke readings (n = 2 dev documents, NOT results)
- 4B (h = 59.5): pert E in W20_40 [1190, 2380) is +0.0055; kvswap removes 1.38; recip carries 0.51.
  - In W5_10: T = +0.018, F_rm 0.91, F_car 0.97.
  - wpert: T in W20_40 is +0.0001; it is −0.0023 in W2_5.
- 2B (h = 124): pert E in W20_40 [2480, 4960) is +0.0063, F_rm 0.72, F_car 0.58. wpert: −0.0004.
- wpert's step-0 excess is not 0 (4B 0.014, 2B 0.063). This is expected: the W3 linears act on step 0 directly.
- Cost: batch 2, four processes sharing GPU 3. ms per document-step:
  - 4B: fp 42.7, pert 36.7, splices 17–23.
  - 2B: fp 26.4, splices 21.
  - Peak memory: 10.1 GB (4B) and 4.7 GB (2B) per process.

## exec_2 re-smoke (fix round after launch_1; code hash e08db234e32393141a2a4d5671fa2bbefcb8d163525a3dc9cf2fed5d582f31ba)
Changed code: aggregate.py (pricing / claim only at W20_40, W5_10 revival flag, fractions omitted when T lo95 <= 0),
panel.py (tokenizer test on every FreeLaw opinion), test_labels.py, known_answer.py, job.sh (WAIT chaining),
launch.sh (two sequential chains), finalize.sh (prints the revival flag), new mem_probe.py.
run70.py is unchanged (sha256 of run70.py is the same as in exec_1), and so are dev_ids.pt's two documents
(devpg-111137, devpg-117493; panel.py's dev logic is unchanged). So the smoke GPU streams (raw_{4b,2b}-{main,w}) are the
production runner's output on the current code, and the re-smoke re-ran the production scorer on them
(`bash code/smoke_check.sh`: aggregate.py, then scripts/score.py).

- Label unit tests (results/sanity/test_labels.json): **29/29 pass**. The 11 new ones:
  - an unpriced window gives pricing None and no_tail None;
  - revival flag 1 when both sources have T lo > 0 and DOMINANT-KV, with T below tau;
  - revival 0 when one source is MIXED, when one source has T lo < 0, or when a source is missing;
  - strip_fractions removes F_rm / F_car when T lo <= 0, keeps R / C, and keeps the fractions when T lo > 0.
- score.py on results/smoke: verdict hold, problems [], lock_ok true. The win row verdict_win_flag has value 0.0
  (n 2) and the kill row verdict_kill_flag has value 0.0 (n 2).
- Smoke metrics: W20_40 carries the pricing label (UNRESOLVED, n = 2). W2_5 / W5_10 / W10_20 carry pricing None and
  only carrier labels (W5_10: DOMINANT-KV on the n = 2 dev documents, not a result). Claim HOLD: "a registered source
  is missing". revival_W5_10 flag 0, for the same reason.

### Known-answer contrast, exec_2 (code/known_answer.py; production aggregate on synthetic 4B streams, 40 docs/source)
| case | planted (per source: pert / kvswap / recip excess) | expected | actual | pass |
|---|---|---|---|---|
| A | W20_40 +0.010 / +0.003 / +0.007 both | T 0.010, R 0.007, F_rm 0.70, F_car 0.70, WIN, revival 0 | identical; PRICE + DOMINANT-KV both; WIN; flags 1 / 0; revival 0 | yes |
| B | W20_40 +0.001 / +0.0005 / +0.0005 both | T 0.001 (< tau), KILL, revival 0 | T 0.0010, R 0.0005; NO-PRICE both; KILL; flags 0 / 1; revival 0 | yes |
| C | pg19 as A; freelaw −0.001 / −0.0005 / +0.0005 | freelaw: no carrier label, **no fractions**, R −0.0005 and C +0.0005 with intervals; HOLD | freelaw R −0.00050 [−0.00060, −0.00040], C +0.00050 [+0.00045, +0.00054], F_rm / F_car absent, carrier none; HOLD; flags 0 / 0 | yes |
| D (new) | W20_40 as B; W5_10 +0.0015 / +0.00045 / +0.00105 both (below tau) | KILL; W5_10 no pricing label; revival 1 | KILL; W5_10 pricing None; W5_10 T [0.00134, 0.00166] / [0.00136, 0.00165], DOMINANT-KV both; revival 1 | yes |

The registered differences follow the formulas in sign and size. A: R = 0.010 − 0.003 = +0.007, F_rm = 1 − 0.3 = 0.70,
F_car = 0.7. C: R = −0.001 − (−0.0005) = −0.0005 and C = +0.0005, reported in nats/token. D shows that KILL (both
sources below tau at W20_40) and revival flag 1 (DOMINANT-KV with T lo > 0 at W5_10) now coexist; the exec_1 code
copied the pricing verdict into the revival record. Tolerance: 1e-4 absolute (1e-2 on ratios). Output:
results/smoke/known_answer.json.

### Memory / speed probe (E-0070-memprobe, GPU 3 alone, code/mem_probe.py; results/memprobe/{4b,2b}.json)
Real panel documents, run70's own prefill / splice / decode. The peak cache set (base + 2 snapshots at P+T_r + the
live cache at P+S = 10,496 rows) is rebuilt and the last 40 steps are decoded. ms/step = mean over 40 decode steps.
| model | batch | peak alloc (GB) | process (nvidia-smi MiB) | ms/step early / late | ms per doc-step |
|---|---|---|---|---|---|
| 4B | 16 | 24.4 | 27,222 | 33.4 / 31.1 | 2.0 |
| 4B | 32 | 40.9 | 46,330 | 34.0 / 47.5 | 1.27 |
| 4B | 48 | 57.5 | 68,090 | 50.2 / 70.5 | 1.26 |
| 2B | 24 | 16.2 | 17,840 | 25.6 / 22.3 | 1.0 |
| 2B | 48 | 28.9 | 31,360 | 22.2 / 27.4 | 0.52 |
| 2B | 64 | 37.4 | 40,482 | 25.2 / 35.1 | 0.47 |
At every size the peak equals the prefill peak (the reference torch chunk_gated_delta_rule over 4,096 tokens). The decode-time cache set stays below it.
Chosen: 4B batch 32 + 2B batch 48, one process per model at a time: 77,690 MiB worst case of 97,887 MiB.

## exec_3 re-smoke (fix round after launch_2; code hash 6afec839decbee009b324e0826e3c9c6587f73eb7418e0d5ef9639e795e5f300)
Changed code:
- **run70.py.** A document has P + S = 10,496 tokens. The final decode step S−1 has no target, so its NLL stays NaN;
  margin and argmax are still recorded. The input assert is now ≥ P + S (was P + S + 1). run.json records noop and
  noop_steps.
- **clock.py.** min_tokens_eligible = 4096 + 1024 + D_max (no +1).
- **elig_v3.py (new).** Rewrites only that field of results/clock.json, 10,497 → 10,496, and keeps the old value as
  min_tokens_eligible_exec1. h, D and the windows are unchanged, so no GPU rerun was needed.
- **aggregate.py: sanity gate before any write.**
  - Checks:
    - noop_fp and noop_pert exist and, for every tested document, are finite and bit-identical (NLL and argmax) to
      the reference over the full window [T_r, T_r + noop_steps). The reference must be finite there too.
    - fp is identical across the two processes.
    - pert's step-0 excess is 0.
    - fp is finite before the final step.
    - With --expect_n / --expect_streams: the document count and the stream set.
  - Window means use np.mean and assert finite values (they were nanmean). Windows must end at or before S−1.
  - On a failure: exit 2, write sanity_failed.json, and write no per_unit.jsonl, metrics.json or outputs.jsonl.
    Stale copies are removed at the start.
- **finalize.sh.**
  - Removes finalize.done first.
  - Passes --expect_n (panel size) and --expect_streams (all six).
  - Checks the written sanity block again: steps 256, 0 non-finite, gate_pass. If that check fails, it deletes the
    verdict rows and exits 1.
- **known_answer.py.** The synthetic streams now match run70's layout: NaN final step, no-op rows over 256 steps, and
  noop_steps. Four gate cases were added.
- **smoke_check.sh.** Uses the smoke3 run ids and the gate arguments.

### Panel regenerated at 10,496 tokens (code/panel.py, log results/logs/E-0070-panel-v3.log; diff results/panel_v3_diff.txt)
| | exec_2 (L = 10,497) | exec_3 (L = 10,496) |
|---|---|---|
| PG-19 frame / eligible / panel | 150 / 145 / 145 | 150 / 145 / 145 |
| FreeLaw frame / tokenized / eligible / panel | 5,094 / 5,061 / 360 / 200 | 5,094 / 5,061 / 360 / 200 |
| panel doc list and order, eligible_not_drawn | — | identical |
| panel_ids / dev_ids | [345, 10497] / [2, 10497] | [345, 10496] / [2, 10496] = exec_2 ids[:, :10496] exactly |

No in-frame document has exactly 10,496 tokens, so the seed-70070 draw is unchanged.

### Sanity (smoke3 streams, metrics.json "sanity"; gate_pass true for both models)
| check | expected | 4B | 2B | tolerance |
|---|---|---|---|---|
| noop_fp vs fp over [1024, 1280), 2 docs, all 256 steps | finite, identical NLL and argmax | 0 non-finite (noop and ref), identical, max diff 0.0 | same | exact |
| noop_pert vs pert, same window | same | same | same | exact |
| fp main vs fp w process (6400 steps) | identical | true | true | exact |
| pert step-0 excess | 0 | 0.0 | 0.0 | exact |
| wpert step-0 excess (reported, not gated) | ≠ 0 (W3 acts at step 0) | 0.0139 | 0.0630 | — |
| fp NLL at final step S−1 = 6399 | NaN (no target) | NaN, NaN | NaN, NaN | exact |
| fp NLL finite at steps 0..6398 | all finite | true | true | exact |
| label unit tests (results/sanity/test_labels.json) | all pass | 25/25 named tests PASS, 0 FAIL | | exact |

Smoke readings are equal to exec_2's (the final step lies in no window). 4B pert W20_40: T +0.00553, R +0.00763,
C +0.00281. 2B: T +0.00632, R +0.00457, C +0.00367.

### Known-answer contrast + gate cases (results/smoke/known_answer.json; all_pass true)
| case | planted | expected | actual | pass |
|---|---|---|---|---|
| A | W20_40 +0.010 / +0.003 / +0.007 both | T 0.010, R 0.007, F_rm 0.70, F_car 0.70, WIN | T 0.0100, R 0.0070, F_rm 0.700, F_car 0.700 both; WIN | yes |
| B | +0.001 / +0.0005 / +0.0005 | KILL | KILL | yes |
| C | pg19 A; freelaw −0.001 / −0.0005 / +0.0005 | HOLD, freelaw R −0.0005, C +0.0005, no fractions | HOLD; R −0.0005, C +0.0005, fractions absent | yes |
| D | W20_40 as B; W5_10 A×0.15 | KILL, revival 1 | KILL, revival 1 | yes |
| G1 | one NaN in noop_pert at one tested step (doc 2, step T_r+200) | exit 2, nothing written | rc 2, files [], "noop_pert not finite+identical … nonfinite_noop 1" | yes |
| G2 | noop_fp off by 1e-3 at one step | exit 2 | rc 2, max_abs_diff 0.001 | yes |
| G3 | NaN in pert AND noop_pert at the same step (the old check skipped it) | exit 2 | rc 2, nonfinite_noop 1, nonfinite_ref 1 | yes |
| G4 | no-op window 255 of 256 steps | exit 2 | rc 2, nonfinite_noop 4 | yes |

The exec_2 check compared only positions where the no-op was finite, so it would have passed G1, G3 and G4. A stale
per_unit.jsonl placed in --out before each gate case was gone afterwards.

### Production scorer (results/smoke/score_out.json)
`python scripts/score.py experiments/E-0070 --results results/smoke`: verdict hold, problems [], lock_ok true. The win
row verdict_win_flag has value 0.0 (n 2) and the kill row verdict_kill_flag has value 0.0 (n 2). The claim is HOLD,
"a registered source is missing" (the dev documents are from neither source).

Note: the first smoke_check on the smoke3 streams stopped at the gate with "4b: step-0 excess of wpert not 0 (0.0139)".
That was a gate bug, not a data fault: wpert's W3 linears act at step 0. The gate now requires 0 only for pert. After
the fix the check passed as above.

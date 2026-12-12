status: running        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0105
<!-- Created at the start of the executor call and updated at every milestone; the PI reads only this page. -->

## Milestones
- [x] code written: code/eligible105.py, run105.py, test105.py, analyze105.py; launchers sjob105.sh + slurm105.sbatch (copies of E-0100's, X / exp / PYTHONPATH changed), x105.sh + job105.sh (gs15)
- [x] sanity test: unit tests (a) (b) (c) all PASS bitwise (results/smoke/smoke.md)
- [x] smoke at cap 2,048, 4 items: H_1024, H_256, X_1024, X_256, C all run; analyze105.py runs end to end on them (results/smoke/analyze_smoke_tables.md)
- [x] full run launched: 7 production arms + an S5 reference on engine98i (run ids below and in jobs.jsonl)
- [ ] done (all arms 63/63; analyze105.py on the full rows)

## exec_1 (2026-12-12 21:56-22:15)

**Eligible items (step 1).** Of the 400 E-0100 raw98g items, R is correct on 312 and S5 caps on 123. **63 items** have R correct AND S5 capped
(results/eligible.json; first 8,192 S5 gen_ids per item in results/s5_prefix.json; items in results/items105.json). R correctness comes from
E-0100 results/outputs.jsonl (finalize100 over raw98g with the finalize87 grader). S5 "capped" is the raw98g row's hit_cap; finalize100 scores
every capped row 0. By fp-length bin: 4-8K 5, 8-16K 24, 16-32K 29, cap 5. By level: L3 14, L4 19, L5 30. The prereg expected about 100-130
items. At n = 63 the binomial SE of a share is <= 0.063, not 0.05. The WIN (0.50) and KILL (0.15) thresholds are still about 5.5 SE apart.

**Mechanism (step 2): per-row switch inside one tiered, graph-captured engine98i slice. No two-phase handover.**
- `HandoffStore` subclasses engine98i's S5 FastStore (S2_GGA_PW). Each GDN layer gets an fp32 state F [MF, H, 128, 128] and a per-row flag hp.
  Both live in the slice's state dict, so tier views, compaction moves and graphs carry them unchanged.
- When a row's own generated count reaches t, its codes + PW queue are decoded once (the same _dec kernel, logical state O + Σ p vᵀ) into
  F[r], and hp[r] is set to 1. From the next step on, the decode op runs on where(hp, F, codec decode). For hp rows it drops the PW read-out
  correction and writes the new state back to F. The codec still encodes those rows, but nothing reads the result.
- t = 0: the row's prefill runs with the statequant carry bypassed (the op R runs), and F starts from the fp32 prompt-end state.
- X_t: R engine, prompt + the raw98g S5 row's first t gen_ids, re-prefilled. The item's generator is advanced t draws, as H's is at its
  switch. The run continues to the same 32,768 total generated tokens. Output gen_ids = prefix + continuation.
- C: R with seed SEED_BASE + idx + 1000.

**Unit tests (step 3)** (gs15 GPU 1 / 4, RTXPro6000, 2 items, cap 2,048, B 2, graphs on unless noted; results/smoke/smoke.md):
- (a) H with t = cap vs S5: gen_ids, margins, lps and ents are bitwise equal on both items.
- (b) H with t = 0 vs R: the same four signals are bitwise equal on both items, and both rows switched.
- (c) Probe run (H t = 1024, eager): at each row's first fp32 step, the state fed to the op equals the codec's decode of that step,
  bitwise, in 48 of 48 layer checks (2 rows × 24 GDN layers), max |diff| 0.

**Speed note (D-077):** at B 2, H runs at 45-46 tok/s, the same as S5 (47), against R's 93. The codec's encode and decode still run for
switched rows. Results are unaffected; this is only a cost. At production size (B 63, tier 64) the gap is larger: H takes 0.147 s/step
against C's (R engine) 0.037 s/step, about 4x. A fix would skip the codec work once every row in the view has switched.

**Production (step 4)**, all at cap 32,768, max batch (B = 63 = all items in one slice, tier 64), sdpa, RTXPro6000:

| run id | arm | where | id | state at 22:13 |
|---|---|---|---|---|
| E-0105-H4096 | H_4096 | gs15 GPU 1 | pid 908059 | running, 1,000 steps in 147 s, peak 61 GiB |
| E-0105-H1024 | H_1024 | gs15 GPU 2 | pid 908139 | running, same rate |
| E-0105-C-gs15 | C | gs15 GPU 4 | pid 908907 | running, 1,000 steps in 37 s (about 30-60 min in all; moved from Slurm 1764410, cancelled while PENDING) |
| E-0105-H8192 | H_8192 | Slurm rtx | 1764406 | PENDING (Priority) |
| E-0105-X1024 | X_1024 | Slurm rtx | 1764407 | PENDING (Priority) |
| E-0105-X4096 | X_4096 | Slurm rtx | 1764408 | PENDING (Priority) |
| E-0105-X8192 | X_8192 | Slurm rtx | 1764409 | PENDING (Priority) |
| E-0105-S5i | S5 on engine98i (extra reference, not registered) | Slurm rtx | 1764411 | PENDING (Priority) |

- Rows go to `<out>/<arm>.jsonl`. gs15 writes to gs15:/SSD/actquant_rloop/E-0105/raw; `bash code/x105.sh pull` copies it to
  /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0105/gs15/raw. Slurm writes to /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0105/raw.
  Both are /SSD/actquant_rloop/E-0105/... inside the container.
- Runs resume: a rerun with the same --name skips ids already written.
- **Projected end.** The gs15 arms run 32,768 steps at 0.15 s/step now, and the step time grows with context. They should end around
  00:30-01:30 on 12-13. Each Slurm arm needs about 1.5-2.5 h after it starts; the queue is the unknown.
- If gs15 GPUs free up first (E-0100's short200 jobs on 0, 5, 6, 7 were due to end around 22:30), a later call can cancel a PENDING Slurm
  job and rerun it with `bash code/x105.sh run <new run_id> <gpu> "python -u /SSD/actquant_rloop/E-0105/code/run105.py --arm .. --t .. --name .. --out /SSD/actquant_rloop/E-0105/raw"`.
  This is how C was moved.

**Analysis (step 5).** No production row had finished when this call ended. analyze105.py ran on the smoke rows only (cap 2,048, where all
rows cap, as expected for these items). Use it on the full rows:
`bash code/x105.sh pull; bash code/sjob105.sh E-0105-an1 cpu "python /SSD/actquant_rloop/work/rloop/experiments/E-0105/code/analyze105.py /SSD/actquant_rloop/E-0105/analysis --raw /SSD/actquant_rloop/E-0105/raw,/SSD/actquant_rloop/E-0105/gs15/raw"`
(writes per_unit.jsonl, metrics.json, tables.md). It reports, per arm:
- recovery (share correct, capped = 0, finalize87 grader), with a 95% bootstrap CI over items;
- cap rate, tokens, closed share, repeat ratio of capped rows, switched share;
- the result net of C, in three forms (see Deviations);
- breakdowns by fp bin and level; t is the arm.

It also applies the rule: WIN if net(H4096) >= .50, KILL if net(H1024) <= .15, else HOLD, and INCOMPLETE until H1024, H4096 and C each have 63 rows.

## Against published work

## Calls
- 2026-12-12 · exec_1 · built the eligible list, the runner, unit tests, smoke and analyzer; launched production · E-0105/{code/*, results/{eligible,items105,items_smoke,s5_prefix}.json, results/smoke/*, jobs.jsonl, report.md}

## Breakdown and outputs
(pending the production rows)

## Deviations from the prereg
- **n = 63, not ~100-130.** That is how many raw98g items satisfy R correct and S5 capped. The short200 (engine98i) rows were not added:
  they are MATH L1-2 items run under a different engine, and their S5 cap rate was not checked in this call. This does not change what the
  win / kill rows compare. The CI is wider (SE <= 0.063).
- **Engine mix.** Eligibility and the X_t prefixes come from engine98g rows (raw98g). Every new arm runs on engine98i, as D-081 requires.
  engine98i is not bitwise equal to engine98g, so some eligible items may not cap under S5 on engine98i. The extra S5i arm measures how many
  do; it gives the S5 endpoint on the same engine. C plays the same role for R.
- **"Net of (1 - acc_C)" is ambiguous.** The analyzer reports the literal form, net = recovery - (1 - acc_C), and applies the rule to it.
  Next to it, it gives recovery - acc_C (paired) and recovery / acc_C. The PI should confirm which form the WIN / KILL rows mean.
- **Smoke t values.** The smoke at cap 2,048 used t = 256 and 1,024. t = 4,096 and 8,192 exceed the smoke cap; they use the same code path
  with a different number.
- **Not computed yet.** First-loop onset and the 10 transcripts per arm around the switch are left for the read after the rows are in.

## Problems / what a fix round needs
- H runs at the S5 speed after the switch, about 2x R per token at B 2, because the codec keeps encoding switched rows (see the speed note).
- The Slurm RTXPro6000 queue was all PENDING (Priority) at 22:13.

## Cleanup
- Deleted: /tmp/eligible.json, a transient copy. gs15 /SSD/actquant_rloop/E-0105/smoke_an, the analyzer smoke scratch, was removed.
- Left on purpose:
  - gs15 /SSD/actquant_rloop/E-0105/{code,e100,results,logs,raw,smoke}: the running jobs and their outputs. smoke/ is already pulled to results/smoke/raw.
  - /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0105/raw: the Slurm output dir.

- PI 12-12 23:2x (user: "그 비용을 차라리 긴입력 벤치마크 재는 게 낫지"; D-086 output cap 16K): every E-0105 job stopped (gs15 H1024 / H4096 /
  H8192 / C, Slurm X1024 / X4096b / X8192 / S5i). Rows kept on gs15 /SSD/actquant_rloop/E-0105/raw (C 42, H1024 12, H4096 14, H8192 9).
  E-0105 paused; to be re-run at cap 16,384 (eligible = R correct within 16K and S5 capped at 16K) after the long-input runs.

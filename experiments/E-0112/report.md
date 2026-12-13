status: done           # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report {id}
<!-- Created at the start of the executor call and updated at every milestone; the PI reads only this page. -->

## Milestones
- [x] code written (code/replay112.py)
- [x] sanity test (ran; A<=B<=pool monotone; single request always fits)
- [ ] smoke through the production scorer (1-2 units; per_unit.jsonl written; score.py runs)
- [ ] full run launched (run ids in jobs.jsonl)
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


## exec_1 (2026-12-13, CPU only, no GPU)
Files: code/replay112.py, results/table.md, results/table.json. Run: `python3 code/replay112.py` (seconds).
- Inputs: E-0108 gs15 math_scores.jsonl (400 MATH items per arm) and zebra_scores.jsonl (100/arm), arms K (fp32+KV3) and K3S5 (GGA+PW+KV3); bytes = joint108 kv_bytes, ST 50,331,648 / 9,088,000 (copied). **E-0109 rows not replayed**: its raw rows are on gs15 /SSD, not readable here; only the table/bytes.json exist. GGA@5/6 states (8.9 / 10-11 MB) are within 2 MB of S5's 9.09 MB, so admission is the same to first order.
- GPU pool: 96 GiB minus **21.2 GiB** (E-0098 exec_7 B=1 whole-engine peak, weights + workspace) = **74.8 GiB**. exec_22 peaks (e.g. 80.9 / 62.9 GiB at MF 512) include KV and were not used. Pressure sweep: pools 1, 2, 4, 8, 16, 32, 74.8 GiB. Slots 64 / 512; reservation at the oracle final length (optimistic) or at cap; item order + 3 random orders. Prefill time ignored; switch cost 0.
- Policy D (PM-KVQ-style, 4/3/2 bit by position) has bytes only: no PM-KVQ rows, so accuracy n/a.

### Result
- **At the real pool (74.8 GiB) there is no extra admission** in the 512-slot case: all 400 MATH / 100 zebra requests fit under every policy (steps 16,384 = the cap for all). With 64 slots the slots bind from 16 GiB up and the pool is irrelevant.
- **Extra admission appears only under pressure**: B and C admit more than A when the KV pool is at most ~32 GiB (512 slots, MATH), at most ~8 GiB (64 slots). MATH, 512 slots, oracle: 8 GiB mean 52.9 (A) vs 72.9 (B) / 72.5 (C); 16 GiB 94.7 vs 110.1 / 114.3; 32 GiB 158 vs 220 / 229; steps at 32 GiB 23.6k vs 16.4k. Low pressure (1-4 GiB): B/C +30-40 %. Max concurrency at 4 GiB: 38 vs 66 (B) / 61 (C).
- C (switch only when blocked) tracks B within 1-5 % on throughput; it keeps A's accuracy only when never blocked.
- **Accuracy cost**: pooled accuracy of all requests: MATH K 0.670 vs K3S5 0.652; zebra K 0.589 vs K3S5 0.449 (E-0108 rows; the zebra loss is the known long-output damage). B pays this for every request; C pays it only for converted requests, under pressure.
- The state saving is 41.2 MB per request vs about 86 MB of KV3 at 13K tokens, so it is up to a third more concurrency when memory binds, and nothing when it does not.

### PARK decision line
Extra admission: **YES, but only at memory pressure** (KV pool <= ~32 GiB for 512 slots, <= ~8 GiB for 64 slots; none at the 74.8 GiB pool). So not REJECT on bytes alone: the matched serving comparison is justified only if the target regime is a pool below ~32 GiB (or higher MF than 512). At the charter's 96 GiB card the replay gives no admission gain. Gate to proceed: a measured switch peak and zebra-type accuracy loss, which this replay does not cover.

## Calls
- 2026-12-13 exec_1 · wrote and ran the CPU byte replay · code/replay112.py, results/table.md, results/table.json, report.md

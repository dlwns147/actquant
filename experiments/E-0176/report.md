# E-0176: does state or KV quantization cause the caps? 2x2 restore from prefill (plan 1220-0838-G_80 S2, user G-106)

status: running_pending_gpu (p1) — nothing scored yet. Panel frozen, code written, jobs queued on gs15 GPU 3, which E-0172's workers hold.

## What exists (2026-12-20, container clock ~00:07)
- Panel frozen and audited: results/lock/LOCK176.json (+ panel_math176.json 360 items, panel_zebra176.json 183 items, freshness176.json: `all_fresh: true`, 0 id / text / public-puzzle overlaps with E-0132..E-0175 and E-0172's manifests). MATH by level 20/50/80/100/110, Zebra 19 grids (2x3 .. 6x6, 62 items with >= 16 cells for naturally long cases). Outcome-blind: no arm output was read.
- Arms (rows K3P / B16P of code/run176.py = E-0172 run169selc.py + one bf16-KV row): a1 DB7/K3, a2 fp32/K3, a3 DB7/bf16, a4 fp32/bf16 (= A0). fp32 plan = the DB7 plan with every head set to 32 bits (same metadata, same codec path). 128-token chunk path, cap 16,384, seeds 162001/162002.
- Analysis frozen in code/analyze176.py (self-tested on synthetic rows only): item-clustered bootstrap, sup-t simultaneous 95% bands, transition tables, open vs post-thinking caps, repetition onset.
- Cost: 4 arms x 543 items x 2 seeds = 4,344 rows, at most 71 M tokens; E-0172's batched K3 rate is ~4,000 tok/s, so ~5 GPU-h at that rate and under 32 GPU-h down to ~620 tok/s. No shrink needed unless the bf16-KV arms are > 6x slower. Real numbers come from the preflight and the first main job.

## Not done / open
- GPU 3 is held by E-0172 (its short queue then its long queue run on GPU 3 too, so the prompt's "GPU 3 worker ended" was no longer true when this call started; I did not touch it). code/queue176.sh waits for 3 free checks (+ jitter) and chain176.sh runs the 8-row preflight, gates on it, then the 16 main jobs, then score176.py + analyze176.py (results/scored176.jsonl, results/p1_analysis.md on gs15 /SSD/actquant_rloop/E-0176/results).
- No Slurm job submitted: the RTXPro6000 pool has a long pending backlog (E-0173/E-0174 jobs), so an overflow job would not start soon.
- Untested until the preflight: bf16 KV (label U16) through the chunk path and the fp32 plan under the reference-codec env flags. If either fails, chain176 stops before the main queue (exit 3/4/5, logs/chain176.log).
- Identity check: the panel is disjoint from all earlier items by design, so arm 1 cannot be compared bit-for-bit with E-0169/E-0172 rows on shared items+seeds; also those rows are `sel` summaries (n_gen, tail, think_end), and batch composition changes gen_ids (memory note). Not run; will be stated in p1.md.
- results/probes/p1.md (tables + `## Continue`) is not written yet; the next call pulls results/p1_analysis.* and writes it.

## Continue
1. `ssh -n -F .../origin.conf gs02-gs15 'docker exec aqrl_main tail -20 /SSD/actquant_rloop/E-0176/logs/chain176.log; cat /SSD/actquant_rloop/E-0176/jobs_remote.jsonl'`
2. If the preflight failed, fix run176.py (lock hashes change: re-run code/lock176.py and say so in p1.md), restart worker + chain as in jobs.jsonl.
3. When results/p1_analysis.md exists: pull it, write results/probes/p1.md.

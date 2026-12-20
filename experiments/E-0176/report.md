# E-0176: does state or KV quantization cause the caps? 2x2 restore from prefill (plan 1220-0838-G_80 S2, user G-106)

status: running (p3) — arena OOM fixed (per-arm MF), fp32-state WP assert fixed; preflight arms 2-4 and then 4 throughput probes run detached on gs15 (chain176p3.sh, jobs.jsonl E-0176-p3-chain). Nothing scored; cost decision pending the probes.

## What exists (2026-12-20, container clock ~00:07)
- Panel frozen and audited: results/lock/LOCK176.json (+ panel_math176.json 360 items, panel_zebra176.json 183 items, freshness176.json: `all_fresh: true`, 0 id / text / public-puzzle overlaps with E-0132..E-0175 and E-0172's manifests). MATH by level 20/50/80/100/110, Zebra 19 grids (2x3 .. 6x6, 62 items with >= 16 cells for naturally long cases). Outcome-blind: no arm output was read.
- Arms (rows K3P / B16P of code/run176.py = E-0172 run169selc.py + one bf16-KV row): a1 DB7/K3, a2 fp32/K3, a3 DB7/bf16, a4 fp32/bf16 (= A0). fp32 plan = the DB7 plan with every head set to 32 bits (same metadata, same codec path). 128-token chunk path, cap 16,384, seeds 162001/162002.
- Analysis frozen in code/analyze176.py (self-tested on synthetic rows only): item-clustered bootstrap, sup-t simultaneous 95% bands, transition tables, open vs post-thinking caps, repetition onset.
- Cost: 4 arms x 543 items x 2 seeds = 4,344 rows, at most 71 M tokens; E-0172's batched K3 rate is ~4,000 tok/s, so ~5 GPU-h at that rate and under 32 GPU-h down to ~620 tok/s. No shrink needed unless the bf16-KV arms are > 6x slower. Real numbers come from the preflight and the first main job.

## Not done / open
- GPU 3 is held by E-0172 (its short queue then its long queue run on GPU 3 too, so the prompt's "GPU 3 worker ended" was no longer true when this call started; I did not touch it). code/queue176.sh waits for 3 free checks (+ jitter) and chain176.sh runs the 8-row preflight, gates on it, then the 16 main jobs, then score176.py + analyze176.py (results/scored176.jsonl, results/p1_analysis.md on gs15 /SSD/actquant_rloop/E-0176/results).
- No Slurm job submitted: the RTXPro6000 pool has a long pending backlog (E-0173/E-0174 jobs), so an overflow job would not start soon.
- Untested until the preflight: bf16 KV (label U16) through the chunk path and the fp32 plan under the reference-codec env flags. If either fails, chain176 stops before the main queue (exit 3/4/5, logs/chain176.log).
- Identity check: the panel is disjoint from all earlier items by design, so arm 1 cannot be compared bit-for-bit with E-0169/E-0172 rows on shared items+seeds; also those rows are `sel` summaries (n_gen, tail, think_end), ## p2 (review 1220-0935 fixes), 2026-12-20 container clock ~01:45
- F1: serve176.sh sets E169_KVW=16 for row B16P (3 for K3P); chunk169 counts K3 prefill quantisations (kvq_calls); run176 writes kvw + kvq_calls into each timing record; chain gate requires kvw=16 and kvq_calls=0 for pf_a3/pf_a4 and kvw=3 for pf_a1/pf_a2. code/parity176.py (arm-4 build, label U16, 7,916-token RULER prompt): results/parity176.json gate_pass = true. kvq_calls 0 at w=16 (8 at w=3); prefill KV bf16; argmax equal; max|logit diff| chunk(w=16) vs whole-prompt path 0.19 vs 1.03 for chunk(w=3); plain HF forward vs whole path is also 1.03, so ~1 logit unit is bf16 numerics, not KV quantisation. Caveats: prefill KV w16-vs-whole max abs 4.26 (chunk-order drift, bf16); the decode arena width was not printed (arena_widths None) - decode bf16 rests on label U16 (engine98i builds specs_static [16]*), not on a measurement. The 0.25x threshold is my own and was fixed before the run.
- F2/F3/F6 in code/analyze176.py + score176.py (self-tested on synthetic rows only): bins defined on one seed's A0 and estimated on the other, both directions; gold_present per row; cap-without-gold as a third metric; gold-split transition table; decision cells KV@DB7, KV@fp32, interaction with MDE = (crit+0.8416)*se, 'unresolved' wording frozen. Full text stored in scored rows.
- LOCK176 v2 written before any arm row (v1 kept as results/lock/LOCK176_v1.json). The old p1 preflight row pf_a1_math (old code, K3 either way) is archived in out_pf_v1 on gs15 and is not compared.
- Pushed serve176.sh while the old pf_a1_math was still running (bash reads scripts incrementally); the job ended rc 0 and no stray process remained.
- Not done: identity check against E-0169/E-0172 rows (no shared item+seed by design, see p1); cost projection after preflight (chain gate checks only KV widths and 8 rows, the 32 GPU-h projection is for me to do from tok/s - a single-item preflight runs at ~52 tok/s, so it says little about batched rate; use the first main job's timing_*.jsonl).

## Continue
1. `ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15 'docker exec aqrl_main bash -c "cat /SSD/actquant_rloop/E-0176/logs/chain176.log /SSD/actquant_rloop/E-0176/logs/pf_gate.txt; cat /SSD/actquant_rloop/E-0176/jobs_remote.jsonl"'`
2. If the chain stopped (exit 4/5/6/8 in the log), fix and restart it; code changes change LOCK hashes: re-run lock176.py as a v3 and say so. If the first main job's tok/s projects > 32 GPU-h, apply the shrink rule in LOCK176 (touch STOP, rebuild queue_main with fewer items per stratum, never seeds below 1 or the cap).
3. After results/p1_analysis.md exists on gs15: pull it, write results/probes/p1.md (decision cells first, then tables).


## p3 (2026-12-20 container clock ~02:30)
- Cause of p2 OOM: arena rows E93_MF=512 for every arm; per-row bytes (Tmax 17,408): DB7/K3 125 MiB, fp32/K3 168, DB7/bf16 559, fp32/bf16 601. serve176.sh now picks MF per arm: a1 512, a2 352, a3 96, a4 96 (MF env overrides). Rows per arm are only a concurrency change; cap 16,384, seeds, sampler streams, items unchanged. serve176.sh hash changed -> LOCK176 needs a v3 hash note (not yet written; panel and analysis unchanged).
- Second bug found once a2 got past the arena: all-fp32 plan makes every GDN layer NB = 1 (no code bytes), so gdn126s.step's WP alignment assert fired at the first decode step (the p2 parity gate ran graph=False prefill only and never saw it). Fix = code/gdn126s.py, a copy of eng/code/w3/gdn126s.py with the assert/int32 view skipped when the layer has no class < 16 (fp32 heads never read codes; no numeric change). It shadows the eng copy through PYTHONPATH (serve176 puts code/ first; verified import path before the patch).
- Preflight so far (one item, B = 1, tok/s is single-row speed): a2 math 68 tok/s peak 69.1 GiB (16,384 tok, hit cap); a3 math 44 tok/s peak 62.6 GiB (16,384 tok). a1 rows from p2 (44 / 40 tok/s). Remaining at write time: a2 zebra ok, a3 zebra, a4 math/zebra.
- Chain: code/chain176p3.sh = preflight rows -> KV-width gate (kvw 16 + kvq_calls 0 for a3/a4) -> probes: a1..a4 math subsets (random, seed 5, panel items incl. the preflight item; sizes 360/352/96/96) on GPUs 3,5,6, written under out/ with the main names a?_math_s1 so the main run resumes them. It stops after the probes; the 32 GPU-h projection and shrink decision are made by hand from timing_a?_math_s1.jsonl.
- Not yet done: batch-1 vs batched identity comparison for one arm-4 row (preflight item is item 0 of every probe file; compare gen_ids of out_pf/pf_a4_math vs out/a4_math_s1), cost projection, main queue, scoring.

## Continue
1. `ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15 'docker exec aqrl_main bash -c "tail -5 /SSD/actquant_rloop/E-0176/logs/chain176.log; cat /SSD/actquant_rloop/E-0176/logs/pf_gate3.txt; tail -20 /SSD/actquant_rloop/E-0176/jobs_remote.jsonl"'`
2. When probes end: tok/s per arm from out/timing_a?_math_s1.jsonl -> project 4 arms x panel x 2 seeds (zebra is shorter; use a4 as the slowest) against 32 GPU-h; if over, shrink per LOCK176 rule before any compared row (the probe rows are random panel items, so shrinking by rank keeps a subset of them). Compare the a4 preflight row to its batched twin. Write LOCK176 v3 note (serve176/gdn126s hashes, per-arm MF). Then launch queue_main (a2/a3/a4/a1 order in mkqueue176.py; probe outputs resume by id) via code/queue176.sh on 3,5,6, then score176/analyze176.

## p4 (2026-12-20)
Projection ~7-10 GPU-h < 32, no shrink; v3 lock note written; main run launched on gs15 GPUs 1-7 (chain176p4.sh). See results/probes/p4.md.

## Status (p5, 2026-12-20)
2x2 restore run scored (4344 rows, 16 files full counts). State error accounts for ~all resolved excess caps/accuracy loss of DB7/K3 vs A0 (state@K3/joint cap 0.95 MATH, 0.91 Zebra); KV@DB7, KV@fp32, interaction unresolved (MDE 3-8 pp). Details: results/probes/p1.md. Arm-1 identity check vs E-0169/E-0172 not done.

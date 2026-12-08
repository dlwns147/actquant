status: smoke_pending     # running | smoke_pending | done | failed | infeasible | blocked

# Report E-0044

**Status (exec_4, 2026-12-09 02:50):** the code is ported to the tf5 stack (search_tf5, gs15, RTXPro6000; prereg rev 6).
The CPU checks in the tf5 image pass. No gs15 GPU was free during this call: E-0050 holds all 8. A background helper
**E-0044/drive2** (pid 3798599@gsai-login-2, time limit 36 h, ends 12-10 14:47 at the latest; log
`process/helpers/E-0044-drive2.log`) runs `code/drive.sh smoke`. It works in this order:
1. When a gs15 GPU frees up, it launches the smoke **E-0044-smoke5** (`code/smoke.sh`).
2. It pulls the results and runs the gate `code/gate.py`. The gate checks score.py on results/smoke (a value on every
   win / kill row, `problems: []`, lock_ok), FP16 sanity = 0 events, and r0 reproduces >= 0.99.
3. Only if the gate passes, it queues the full run on free GPUs: E-0044-gen-a0..a9, then E-0044-select, then
   E-0044-panel-a0..a9, then E-0044-finalize, then pull.
4. It writes every launch / submitted / end line to jobs.jsonl.
5. It stops launching at the first failed run.
See the "Status (exec_4 end)" line below for the state when this call ended.

**Status (exec_4 end, 2026-12-09 03:00):** smoke_pending. For 10 min of foreground waiting, all 8 gs15 GPUs had a process
(16-97 GB used each). drive2 is alive and polls every 3 min through one ssh master (/tmp/aqrl-e44-cm-*, removed when the
helper exits). Code hash `74c23fad218a7f85c17f2aa9718869e54bac5aac7e07a799c91851de7f36722e`; gate.py records the hash at
gate time. **Next call:**
1. Read `process/helpers/E-0044-drive2.log`, `results/logs/E-0044-smoke5.log` (pulled) and `results/smoke/gate.json` + the
   gate section of `results/smoke/smoke.md`.
2. If the gate passed, the full-run run ids are in jobs.jsonl. When finalize ends, run
   `python scripts/score.py experiments/E-0044 --out experiments/E-0044/verdict.json` and `bash tools/gs15/clean.sh E-0044`.
3. If the smoke or the gate failed, the helper exits without launching the full run: fix the cause, then restart it with
   `bg E-0044 drive3 36 bash experiments/E-0044/code/drive.sh smoke` (use a new run id in drive.sh's smoke stage
   if smoke5's container / rc file exists).

**Status (exec_3, 2026-12-08 10:06):** smoke3 was purged without starting (cluster maintenance). I resubmitted the same
smoke, unchanged code (hash 64ef6ec7…), as **E-0044-smoke4, slurm 1750570** (48 GB pool L40S,RTX6000ADA,A6000), and it is
PENDING. The next call reads `results/logs/E-0044-smoke4.log` instead of smoke3's; the rest of the plan below is unchanged.

**Status (exec_2, 2026-12-07 18:31):** prereg revision 5 (win row = `disagreement_d_upper95_headroom above 0`) is
locked (sha256 1b4e7a93… matches prereg.lock). The overlap problem is gone: `score.py --results results/smoke` now
reports `problems: []`. But the files in results/smoke/ are from smoke 1 (older aggregate.py, no headroom metric), so
the headroom win row shows `no data` → gate not yet passed. **smoke3 (run id E-0044-smoke3, slurm 1749697) is still
PENDING (Priority)** since 17:37 (149 jobs pending on L40S). It runs `code/smoke.sh`, which reads the code at run time;
the code is unchanged since the current hash 64ef6ec7… (checked 18:30), so smoke3 IS the smoke on the current code — I did
not queue a duplicate. Next call: read `results/logs/E-0044-smoke3.log`, run
`python scripts/score.py experiments/E-0044 --results results/smoke`, check every row has a value and no problems,
record it in smoke.md, then `bash code/launch_full.sh`.

## Milestones
- [x] code written (files): `code/common.py` (prompts, parser, events, allocation loading, evaluator build, RestoreCache,
  replay forward), `code/heads.py` (FP16 head identification + energies + ta/tb unit sets + FP16 sanity),
  `code/gen.py` (generation shard), `code/select_panel.py` (counts, hash check, panel), `code/panel.py` (restore arms),
  `code/aggregate.py` (decision rows, two-stage bootstrap, breakdown, outputs.jsonl), `code/test_parser.py`,
  `code/smoke.sh`, `code/launch_full.sh`, `code/finalize.sh`. Current code hash `64ef6ec70da092ff…` (full value in results/smoke/smoke.md).
- [x] sanity test: FP16 model, 20 fresh prompts → 0 divergence events (20/20 correct; expected 0, exact). r0 replay
  reproduces the generated token in 1/1 smoke event (threshold ≥ 99%, full-panel value pending).
- [~] smoke through the production scorer: 1 unit (alloc 0 item 0, one eligible event) through gen → select → panel →
  aggregate; per_unit.jsonl + metrics.json written; score.py shows a value on every row but reports the prereg
  overlap problem → gate not passed (see above). smoke3 (current code) was still PENDING in the queue when this call ended.
- [x] exec_4 (rev 6) port to tf5 / gs15. Changed files, all in code/: `common.py` (SEARCH = search_tf5; `tf5_init()` imports
  model.tf5, which installs the 4.51.3 sdpa as 'sdpa'; TF32 off; `backend()` records versions and `model.config._attn_implementation`;
  `sample()` = ev.sample + packing off + quant_kv_output off, i.e. the fake-quant decode path of E-0045 / E-0048;
  RestoreCache now subclasses `model.tf5.caches.TF5KIVIFakeCache`, which is the unchanged 4.x KIVIFakeCache plus the 5.x
  Cache API). `gen.py` and `panel.py`: use `C.sample`, record the backend (env.json, every panel row); panel.py asserts that the
  r2 / r3 model has the same backend. `heads.py`: `dtype=`, pile read with pyarrow, a k_norm layout assert,
  `set_attn_implementation("sdpa")` for the FP16 sanity, backend recorded. New: `smoke.sh` (gs15), `gs15_inputs.txt`,
  `drive.sh` (gs15 driver), `gate.py` (smoke gate). `launch_full.sh` is now a stub that points to drive.sh. `finalize.sh`:
  header and run ids only. Unchanged: `select_panel.py`, `aggregate.py`, `test_parser.py`, and the prompts / parser /
  events / restore logic. No file outside E-0044 changed.
- [x] CPU check in the actquant:tf5-gs15 image on gs15 (container aqrl_E-0044_cpucheck, --rm, no GPU): transformers 5.26.0;
  Qwen3 k_norm layout unchanged (`k_norm(k_proj(h).view(...)).transpose(1, 2)`); model.tf5 ATTN = `sdpa451`; the
  RestoreCache MRO is RestoreCache → TF5KIVIFakeCache → _TF5CacheAPI → KIVIFakeCache; all 10 allocations satisfy memory ≤ cap
  (e0013_frame); parser fixtures PARSER_OK (correct / splice / near_miss / wrong_record / malformed).
- [ ] rev 6 sanity + smoke (E-0044-smoke5): queued by the helper; no free GPU during this call.
- [ ] full run launched — gated by code/gate.py inside the helper.
- [ ] done

## Results so far (facts)
- Positional heads (FP16, 8 pile-10k docs × 1,024 tokens, criterion in `code/heads.py`): 17 KV heads
  (layers 0: heads 0,2,3,4,5,6,7; 1:1; 9:3; 10:2; 12:0,6; 14:7; 16:6; 19:5; 22:3,4); 18 query heads ≥ 0.5 at one offset
  (best offset 0 for 14 of them, 1 for 4; peak 0.96 at L12 q-head 25). tb = 17 × 16 = 272 (layer, head, pair) units;
  ta = 272 highest-energy units spread over all 288 KV heads (0 per head + the 272 heads whose top pair has the highest energy);
  ta ∩ tb = 0 units. 272 units × 2 dims × 2 B = 1,088 B per token in each arm.
- Cost measured: FP16 phase 95 s total; compressed generation 5.1 s/prompt (L40S); panel 21.4 s/event (6 replays,
  2 weight builds amortized per allocation). Projection: 1,000 prompts ≈ 1.5 GPU-h + setup, 300 events ≈ 1.8 GPU-h → ≈ 4 GPU-h (budget 10).
- Allocation 0 (band_5.155_01): memory 5,529,208,384 B ≤ cap 5,535,139,102 B.
- Prompt freshness (smoke): 0 overlap with 1,202 hashes of the E-0022 / E-0029 panels, 0 gold-key overlap.

## Calls
- 2026-12-07 · exec_1: wrote code/, ran FP16 head identification + sanity and 3 smoke attempts (1: passed pipeline,
  score.py overlap problem; 2: n85 GPU ECC hardware error; 3: pending), set infeasible for the prereg row overlap ·
  files changed: experiments/E-0044/{report.md, jobs.jsonl, code/*, results/heads/*, results/smoke/*, results/logs/*}
  (nothing outside E-0044).
- 2026-12-07 · exec_2: checked prereg rev 5 lock; smoke3 still pending (on current code, hash 64ef6ec7…), scored old
  smoke outputs against rev 5 (no problems; headroom row no data) → status smoke_pending · files changed:
  experiments/E-0044/{report.md, results/smoke/smoke.md, results/smoke/score_out_rev5_oldoutputs.txt}.
- 2026-12-08 · exec_3: smoke3 was purged during the cluster maintenance without starting. I resubmitted the same smoke (code/smoke.sh,
  code hash unchanged 64ef6ec7…) as E-0044-smoke4 (supersedes smoke3), slurm 1750570, `-p L40S,RTX6000ADA,A6000 -q normal`;
  it was PENDING (nodes down/drained/reserved) at 10:06 · files changed: experiments/E-0044/{report.md, jobs.jsonl}.
- 2026-12-09 · exec_4: ported code/ to tf5 / gs15 (see milestones), archived the old-stack heads / smoke
  (results/heads_tf4_L40S, results/smoke_tf4_L40S), pushed to gs15 (`tools/gs15/push.sh E-0044`, 2.8 GB incl. the AWQ table
  hard-linked from assets/), ran the CPU check in the tf5 image, and started helper E-0044/drive2 (smoke → gate → full).
  No GPU was free (E-0050 holds 0-7) · files changed: experiments/E-0044/{report.md, code/*, results/smoke/smoke.md, results/
  heads_tf4_L40S (renamed), results/smoke_tf4_L40S (renamed)}; process/helpers.txt + process/helpers/E-0044-drive*.log
  (written by the kit's bg). Nothing else outside E-0044.

## Implementation choices (where the prereg leaves room)
- Rev 6 venue: the brief and the site notes name tools/gs15/run.sh with aqrl_main. On disk (12-09 02:45), tools/gs15/run.sh
  still starts one container per run, `aqrl_E-0044_<run_id>`, from the same image actquant:tf5-gs15. The aqrl_main version
  exists only in experiments/E-0052/code/gs15 (E-0052 is still running). drive.sh calls tools/gs15/run.sh, so if
  E-0052 installs its version, the later runs use aqrl_main without any change here. Image, stack, GPU type and
  attention backend are the same either way.
- Rev 6 FP16 phase: the head identification is re-run on tf5 (heads.py, eager attention for the attention maps; the FP16
  sanity uses sdpa451). The old-stack result is kept in results/heads_tf4_L40S/. The ta / tb sets of rev 6 come from the tf5 run.
  Whether they equal the old ones is a fact the next call reads (compare the two heads.json files).
- Allocations: "first 5 E-0022 draws per budget by file order" = sorted file names of `E-0022/results/cfgs/*.json`, list order
  inside each file, names `band_<b>_<nn>`: 5.155 → band_5.155_01..05 (band_5.155_00 sits in the later-sorted
  `p1_knap7_knap13_band_5.155_00.json`); 5.762 → band_5.762_00..04. Index 0-4 = 5.155, 5-9 = 5.762. Memory
  (`e0013_frame.memory`, 16K) asserted ≤ floor(b·2^30) per allocation.
- Prompts: HELMET `load_json_kv` template (shots=2, no chat template), JSON object of fresh UUID4 key → UUID4 value records,
  random gold position, largest record count with prompt ≤ 16,284 tokens (16K minus HELMET's 100 generation tokens;
  ≈233 records, 16,224 tokens for item 0); RNG `Random("44044/<alloc>/<item>")`. Greedy ≤ 64 tokens, stop at EOS or a newline after text.
- Parser: first run of ≥ 4 hex/dash chars (needs a digit or ≥ 8 chars, not preceded by a letter/digit) after blanking
  the query key. Divergence types: splice = the wrong continuation equals another record's value at the same offset for
  ≥ 4 hex chars; near_miss = same length, ≤ 2 differing chars; other.
- Model path = t19_gap.py's (AWQ table weights, KIVI+ThinK fake-quant cache, Hadamard KV rotation, residual 128, sink 8).
  The rotation is applied and undone inside fake_quant, so cached keys are in RoPE coordinates: restores need no rotation.
- Restores: a `KIVIFakeCache` subclass overwrites the dequantized (ThinK-masked) keys with the unquantized, unpruned keys of
  the same forward on the restored dims, at prefill and at every decode-time pack. r1/r3 = all dims ("full FP16 key cache"
  read as: no key quantization / pruning error; keys still come from the compressed network). r2/r3 = `q_proj`, `k_proj`
  at 16 bits in every layer (AWQTableModel keeps ≥ 16-bit linears FP16), keys recomputed, other weights unchanged.
- Blinding: ta/tb outcomes exist only in memory; only `disagree` and `union` per event are written.
- Bootstrap: 4,000 resamples, seed 44046 (prereg names no seed).

## Breakdown and outputs
Not available (no full run, no rev 6 smoke yet). The old-stack (tf4, L40S) smoke event below is kept for reference only.
It must not be compared with tf5 / RTXPro6000 numbers. Smoke event (alloc 0, item 0): gold `2770db67-717a-493f-bc48-15938f6c276d`, generated
`2770db67-717a-492f-bc48-430c8f6c828c` (type other), scored token "2" (step 16); r0 top-5 "2" −0.13, "3" −2.13 (gold);
r1 "3" 0.0 (gold, next −19.3); r2 "3" −0.0002; r3 "3" 0.0; largest relative K error at layer 18 (0.40).

## Deviations from the prereg
- Recorded line: top-5 logits / gold token per arm are written for r0, r1, r2, r3 only; for ta/tb they would reveal which
  arm recovers (forbidden by the blinding rule). Does not change what the win / kill rows compare.

## Problems / what a fix round needs
0. (exec_4) Items 1-3 below are history (old stack). Now open: the smoke waits for a free gs15 GPU, because E-0050 holds
   GPUs 0-7. The helper's first instance E-0044/drive (pid 3795177) had two bugs in its poll (an rc file loop that exits 1;
   awk concatenation). I killed it by exact pid. It had launched nothing and written nothing to jobs.jsonl. drive2 runs
   the fixed script.
1. Prereg predictions overlap (above) — PI revises the win row to `disagreement_d_upper95_headroom above 0`.
2. Node n85 had an uncorrectable GPU ECC error (smoke2); `code/launch_full.sh` excludes n85.
3. smoke3 (slurm 1749697) was pending at the end of this call; the next call should read `results/logs/E-0044-smoke3.log`,
   re-run score.py on results/smoke, and record the hash in smoke.md before launching.

## Cleanup
- Deleted: container aqrl_E-0044_cpucheck (`docker run --rm`, gone on exit); gs15 $D/home/inductor and $D/home/triton
  (caches of the CPU check). First helper instance E-0044/drive (pid 3795177 + child 3795178): killed by exact pid; it had
  launched nothing. I made no scratch files.
- Left on purpose: gs15 /SSD/actquant_rloop/E-0044 (2.8 GB, mostly the AWQ table hard-linked from assets/, so ~0.1 GB of its own).
  The smoke and full run use it; remove it with `tools/gs15/clean.sh E-0044` after the final pull. Helper E-0044/drive2
  (pid 3798599, ends 12-10 14:47 at the latest) and its ssh master socket /tmp/aqrl-e44-cm-1f3c…: they run the smoke / gate / full
  run. results/heads_tf4_L40S and results/smoke_tf4_L40S: the old-stack record the audit cites.
  process/helpers/E-0044-drive.log: the evidence for the two poll bugs.

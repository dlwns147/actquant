status: ready     # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0044

**Status (exec_6, 2026-12-08 21:30 UTC, gs15 container 163f1ef530de): READY for the pre-launch check.** Prereg rev 6
(lock 0afc63bd… matches). Smoke **E-0044-smoke6-tf5** (GPU 2, rc 0, 67 s) on the current code passed the gate:
score.py on `results/smoke` shows a value on every win / kill row, `problems: []`, lock_ok; FP16 sanity 0/20 events;
r0 reproduces 2/2; known-answer contrast exact (A: d 0.375 expected and reported; B: d 0). **Code hash
f979ca3647659de69ec69589a70c0b82cc9c2e31fcb202c6e227358115c9c2df** (computed with `code/__pycache__` removed; python
creates it at run time). Launch: from the project root `bash experiments/E-0044/code/launch.sh` → one detached job
**E-0044-full** (`code/full.sh`) on up to 3 free GPUs: gen allocations 0-9 x 100 prompts, select (<= 300 events,
seed 44045), panel (r0 r1 r2 r3 + blinded ta/tb), then `code/finalize.sh` → `results/finalize.done`. Projection on
RTXPro6000 (smoke: 2.9 s/prompt, 12.3 s/event, ~25 s setup per process): gen ≈ 10 x 5.5 min, panel ≈ 300 x 12 s
→ ≈ 50 min wall on 3 GPUs, ≈ 2.5 GPU-h (budget 10). Not started (pre-launch check first).

**Status (exec_5, 2026-12-09, gs15 container 5db169831d83):** Slurm is gone (D-040/041); tf5 port; heads + FP16 sanity +
smoke5 ran on local GPU 5; the call was killed by the container recreation before the gate (smoke5 itself had ended rc 0).

## Milestones
- [x] code written: `code/common.py` (prompts, parser, events, allocations, evaluator, RestoreCache, replay), `code/heads.py`
  (FP16 heads + energies + ta/tb units + FP16 sanity), `code/gen.py`, `code/select_panel.py`, `code/panel.py`,
  `code/aggregate.py`, `code/test_parser.py`, `code/known_answer.py`, `code/smoke.sh`, `code/gate.py`, `code/launch.sh`,
  `code/full.sh`, `code/finalize.sh`. Hash f979ca3647659de6… (full value above and in results/smoke/smoke.md).
- [x] sanity test (tf5): FP16 model, 20 fresh prompts → 0 divergence events (20/20 correct; expected 0, exact); r0 replay
  reproduces the generated token in 2/2 smoke events (≥ 0.99).
- [x] smoke through the production scorer (E-0044-smoke6-tf5): alloc 0 items 0-2, 2 eligible events, gen → select → panel
  → aggregate; score.py: a value on every row, `problems: []`, lock_ok; known-answer contrast exact. Gate passed
  (`results/smoke/gate.json`).
- [ ] full run launched — waits for the PI's pre-launch check (`bash experiments/E-0044/code/launch.sh`).
- [ ] done

## Results so far (facts)
- Positional heads (tf5 / sdpa, FP16, 8 pile-10k docs × 1,024 tokens): identical to the old-stack (tf4, L40S) set — 17 KV
  heads (layer:head 0:0,2,3,4,5,6,7; 1:1; 9:3; 10:2; 12:0,6; 14:7; 16:6; 19:5; 22:3,4), 18 positional query heads.
  tb = 17 × 16 = 272 (layer, head, pair) units; ta = 272 highest-energy units; ta ∩ tb = 0; 1,088 B per token per arm.
- Allocation 0 (band_5.155_01): memory 5,529,208,384 B ≤ cap 5,535,139,102 B (all 10 checked ≤ cap in exec_4).
- Prompt freshness (smoke6): 0 prompt-hash overlap with the 1,202 E-0022 / E-0029 hashes, 0 gold-key overlap.
- Cost measured (RTXPro6000, tf5): generation 2.8-3.0 s/prompt at 16,224 prompt tokens, ~12-25 s process setup; panel
  12.1-12.5 s/event (all arms), 37 s for 2 events with setup; FP16 heads + sanity 108 s.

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
- 2026-12-09 · exec_5 (killed by the container recreation at 04:5x): ported paths to the gs15 SSD staging
  (`/SSD/actquant_rloop/E-0044/{nas,ssd}`), reran tf5 heads + FP16 sanity + smoke5 on GPU 5 (rc 0); no gate, no report update.
- 2026-12-08 21:2x UTC · exec_6: fixed the stale `/NAS/SJ/actquant/rloop` paths (project root now
  /SSD/actquant_rloop/work/rloop); found smoke5's freshness check had read only 328 of 1,202 old hashes (two E-0022 files
  silently skipped; exec_5's assert fix came after smoke5) → re-smoked as E-0044-smoke6-tf5 (GPU 2, rc 0, 1,202 hashes,
  0 overlap); added the known-answer contrast; replaced the ssh/docker driver (gs15-from-login-node, no longer applicable)
  with a local `launch.sh` + `full.sh`; ran the gate (passed) → status ready · files changed:
  experiments/E-0044/{report.md, jobs.jsonl, code/common.py, code/smoke.sh, code/finalize.sh, code/known_answer.py (new),
  code/launch.sh (new), code/full.sh (new), code/drive.sh (deleted), code/launch_full.sh (deleted),
  results/smoke/* (smoke6 outputs overwrite smoke5's; smoke.md rewritten; gate.json; known_answer/),
  results/logs/E-0044-smoke6-tf5.log}. Nothing outside E-0044 changed.

## Implementation choices (where the prereg leaves room)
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

- Paths (exec_6): SEARCH = the tf5 tree staged at `/SSD/actquant_rloop/E-0044/nas/actquant/search_tf5` — its code is
  identical to `/SSD/actquant_rloop/work/search_tf5` (`diff -rq`, .git / save excluded) and only it has the Qwen3 AWQ table
  under save/; freshness files from `/SSD/actquant_rloop/E-0044/nas/actquant/rloop/experiments` (the project checkout
  lacks E-0022's panel hash files; the two E-0029 files are byte-identical to the project's); pile-10k from
  `/SSD/actquant_rloop/E-0044/ssd/hf_home`; E-0022 cfgs from the project (identical to the staged copy).
- Launch (exec_6): one job E-0044-full on ≤ 3 GPUs free at launch (GPU cap in this call's brief); allocation a runs on lane
  a mod n_lanes, gen.py resumes partial shards; per-step logs `results/logs/E-0044-full-<step>[-a<a>].log`.

## Breakdown and outputs
Full run not started. Smoke (alloc 0 = band_5.155_01, budget 5.155; 3 prompts):
| level | prompts | eligible | panel | d | union | r0 | r1 | r2 | r3 | r0 gold lp | r0 margin |
|---|---|---|---|---|---|---|---|---|---|---|---|
| budget 5.155 / alloc 0 / type other / K-err layer 18 | 3 | 2 | 2 | 0.5 | 0.5 | 0.0 | 1.0 | 1.0 | 1.0 | -0.985 | 0.5 |
Output types: 2 divergence (both type `other`, both scored at step 16), 1 other_value (item 1: generated
`68e46239-1d9a-4d4e-859a-999999999999`, gold `b0b72de4-…`: no shared prefix, not eligible; note the repeated-9 tail).
Item 2 also ends in a repeated digit (`…-2d0255555555`). Generated length 35-39 tokens (value + `\n\nKey`).
- Event item 0 (r0 loss, r1/r2/r3 win): gold `2770db67-717a-493f-bc48-15938f6c276d`, generated
  `2770db67-717a-492f-bc48-4306cffe846d`; scored token "2" vs gold "3". r0: "2" −0.577, "3" −0.827 (margin 0.25);
  r1: "3" 0.0, "2" −18.9; r2: "3" −0.0, "2" −11.5; r3: "3" 0.0, "2" −20.6. Largest relative K error layer 18 (0.40).
  ta/tb disagree = 1, union = 1.
- Event item 2 (r0 loss, r1/r2/r3 win): gold `c9ba104f-7719-4f87-…`, generated `c9ba104f-7719-4f86-…`; scored "6" vs gold
  "7". r0: "6" −0.394, "7" −1.144 (margin 0.75); r1: "7" −0.0, "8" −16.9; r2: "7" 0.0, "8" −18.1; r3 "7" 0.0. ta/tb disagree
  = 0, union = 0 (neither targeted restore recovers).
Both smoke events sit at a low r0 margin (0.25 / 0.75 nats) and both full restores (cache, q/k weights) recover them with a
margin > 11 nats.

## Deviations from the prereg
- Recorded line: top-5 logits / gold token per arm are written for r0, r1, r2, r3 only; for ta/tb they would reveal which
  arm recovers (forbidden by the blinding rule). Does not change what the win / kill rows compare.

## Problems / what a fix round needs
None open. Old items (prereg row overlap → rev 5; n85 ECC error; Slurm queue / maintenance) are closed by rev 5/6 and the
move to gs15.

## Cleanup
- Deleted: `code/__pycache__/` (python byte cache, 1 file, would change the code hash); my scratch known-answer dry run
  in the scratchpad (~150 KB); empty dirs `/SSD/actquant_rloop/E-0044/{runs,home}` (exec_4 staging leftovers);
  `code/drive.sh`, `code/launch_full.sh` (obsolete launchers, kept in git history).
- Overwritten: smoke5's `results/smoke/{raw,per_unit.jsonl,metrics.json,breakdown.json,outputs.jsonl,score_out.txt}` by smoke6
  (same pipeline; smoke5's log `results/logs/E-0044-smoke5-tf5.log` kept as the record of the heads run).
- Kept on purpose: `/SSD/actquant_rloop/E-0044/{nas,ssd}` (2.8 GB: tf5 tree with the AWQ table, freshness files, pile-10k;
  the full run reads them); `results/smoke/known_answer/` (152 KB, cited by smoke.md); `results/heads*`, `results/smoke_tf4_L40S/`
  (cited). No process of mine is running (smoke6 wrapper 7012 ended; pid 7000 is a defunct zombie entry of the launch shell, no resources, reaped by init).

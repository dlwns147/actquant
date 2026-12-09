status: done        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0044

**Status (exec_9, 2026-12-08 23:1x UTC, gs15 container 163f1ef530de): READY for the pre-launch check (fix round after
launch_3.md, ok_to_launch false).** Code hash **60d2f12a584a14acfbd157fa485bfdb4b8ec31ac3172b7fe437894c646755359** (inside experiments/E-0044:
`find code -type f -not -path '*/__pycache__/*' | sort | xargs sha256sum | sha256sum`).
Fixed: (1) `common.replay_status` returns `ok` once the current token reaches the wrong-character position with every
emitted value char matching gold, including a token that completes the gold value exactly (no extra greedy step; the
overrun check sees only that token's chars); exact-match fixture now expects `ok`. (2) `common.value_span(text, key,
answer)` accepts a short digit-free hex run in the answer position when its first >= 4 chars match gold (fixture: gold
`abcdf…`, output ` abcde` → divergence, prefix 4, eligible with `f` as the gold next token); prose checks kept and extended.
Re-smoke **E-0044-smoke10-tf5** (GPU 2, rc 0, ~6 min incl. load) on exactly this tree: test_parser PARSER_OK,
known-answer A/B/C exact, FP16 sanity 0/20, r0 reproduces 2/2, gate passed (smoke-start = gate = launch-tree hash
60d2f12a…), score.py on results/smoke a value on every row, `problems: []`, lock_ok. Same 2 events and outcomes as
smoke9 (all replays one token, so neither fix fired in the smoke). **Not launched.** Launch unchanged:
`bash experiments/E-0044/code/launch.sh` from the project root.

**Status (exec_8, 2026-12-08 23:1x UTC, gs15 container 163f1ef530de): READY for the pre-launch check (fix round after
launch_2.md, ok_to_launch false).** Code hash **f41ad280cb011235e9d97554c6e9e11141de746dc39dd37ab9d6e8e69c1c065c** —
one command everywhere (smoke.sh, gate.py, launch.sh, full.sh), run inside experiments/E-0044:
`find code -type f -not -path '*/__pycache__/*' | sort | xargs sha256sum | sha256sum`.
Fixed: (1) recovery check (`common.replay_status`, used by panel.py): a value character past the gold endpoint is a
failure (`…ab` → `abc` / `ab-` = bad), a delimiter or EOS after the complete value is ok, a replay ending exactly at the
endpoint gets one more greedy step; (2) `common.make_prompt` re-checks the final prompt with its selected query and drops
the last non-gold record until it fits (deterministic, gold kept, `n_trimmed` recorded; no assertion) — a scan of all
1,000 registered prompts (`results/prompt_scan.json`) finds **15 that need a 1-record trim** (allocs 1-9; none in alloc 0),
each of which would have aborted its shard before; (3) hash: launch_2's b058ac8f… came from two obsolete launchers
(`code/drive.sh`, `code/launch_full.sh`) that were back in code/ (deleted by exec_6, restored from git); deleted again.
smoke.sh records the hash at its start, gate.py fails if the tree changed since, and launch.sh refuses (exit 4) unless the
launch tree's hash equals a passing gate.json's. Re-smoke **E-0044-smoke9-tf5** (GPU 2, rc 0, 75 s) on exactly this tree:
gate passed (smoke-start = gate = launch-tree hash f41ad280…), score.py on results/smoke a value on every row,
`problems: []`, lock_ok; FP16 sanity 0/20; r0 reproduces 2/2; known-answer A/B/C exact; same 2 events and outcomes as
smoke8. Verdict path unchanged: `results/registered_verdict.json` (calls/pi_scoring_note.md). **Not launched** (brief).
Launch unchanged: `bash experiments/E-0044/code/launch.sh` from the project root.

**Status (exec_7, 2026-12-08 22:2x UTC, gs15 container 163f1ef530de): READY for the pre-launch check (fix round after
launch_1.md, ok_to_launch false).** Code hash **ca46883f10f23f8a75814f61289ce5e24b0d8e121d78d72ab5e2911afbdf7010**.
Fixed in code/: (1) `heads.py` ta = global top-272 (layer, kv head, pair) entries by energy; (2) FP16: `heads.py` loads
torch.float16, `common.build_evaluator` dtype torch.float16, `common.sample` asserts every parameter float16 (after casting
the 180 AWQ-clipped linears that the stack's clamp promotes to float32, see Implementation choices), RestoreCache asserts
float16 restore keys; (3) `common.detect_event` rejects exhausted parsed prefixes (label `truncated`) and asserts the
mismatch lies inside both values; (4) `select_panel.py` reconciles excess and deficit (minimum one, total asserted
<= 300; [100,100,100,94,1×6] → 300); (5)/(6) score.py (kit, not edited) checked on a scratch full-results copy: invalid
(one-unit rows) and hold (zero events) — the prereg cannot be decisively scored by score.py as written (Problems);
`aggregate.py` now also writes `registered_verdict.json`, the rows applied as written (count kill stands alone; known-answer
case C). Heads regenerated in FP16 and smoke rerun: **E-0044-smoke8-tf5** (GPU 2, rc 0, 77 s) — FP16 sanity 0/20 events,
r0 reproduces 2/2, known-answer A/B/C exact, gate passed (score.py on results/smoke: a value on every row, `problems: []`,
lock_ok). Not launched (brief: do not launch). Launch unchanged: `bash experiments/E-0044/code/launch.sh` from the root.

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
  `code/full.sh`, `code/finalize.sh`. Hash ca46883f10f23f8a… (exec_7; full value above and in results/smoke/smoke.md).
- [x] sanity test (tf5, exec_7): torch.float16 model, 20 fresh prompts → 0 divergence events (20/20 correct; expected 0,
  exact); r0 replay reproduces the generated token in 2/2 smoke events (≥ 0.99).
- [x] smoke through the production scorer (E-0044-smoke8-tf5, exec_7 code): alloc 0 items 0-4, 2 eligible events, gen →
  select → panel → aggregate; score.py on results/smoke: a value on every row, `problems: []`, lock_ok; known-answer
  A/B/C exact. Gate passed (`results/smoke/gate.json`).
- [x] exec_8 fix round (launch_2.md): replay_status, fit_prompt, hash reconcile; smoke9 (hash f41ad280…) gate passed.
- [ ] full run launched — waits for the PI's pre-launch check (`bash experiments/E-0044/code/launch.sh`).
- [ ] done

## Results so far (facts)
- exec_7 heads (torch.float16): same 17 positional KV heads; new ta = global top-272 by energy → 175 distinct KV heads
  (≤ 13 pairs per head), pair indices 18-63 (none in pairs 0-15), ta ∩ tb = 0; 175 of 272 units shared with exec_6's ta.
  Energy of ta's last unit 73.771 vs the 273rd 73.757. FP16 sanity: 20/20 correct (0 events).
- (exec_6, BF16 load) Positional heads (tf5 / sdpa, 8 pile-10k docs × 1,024 tokens): identical to the old-stack (tf4, L40S) set — 17 KV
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
- 2026-12-08 22:0x-22:2x UTC · exec_7 (fix round, launch_1.md): fixed ta (global top-N), FP16 loads + asserts (and the
  float32 cast-back), detect_event prefix rules, quota reconcile; added registered_verdict.json, known-answer case C, the
  full-path score.py check in gate.py, parser fixtures; regenerated heads (FP16) and the smoke: E-0044-smoke7-tf5 (rc 1:
  float32 params caught by the new assert) then E-0044-smoke8-tf5 (rc 0); gate passed → status ready · files changed:
  experiments/E-0044/{report.md, jobs.jsonl, code/heads.py, code/common.py, code/gen.py, code/select_panel.py,
  code/aggregate.py, code/known_answer.py, code/gate.py, code/test_parser.py, code/smoke.sh, code/finalize.sh,
  results/heads/* (new FP16), results/heads_bf16_exec6/ (moved), results/smoke/*, results/logs/E-0044-smoke7-tf5.log,
  results/logs/E-0044-smoke8-tf5.log}. Nothing outside E-0044 changed. Note: smoke7's launch chain was backgrounded as a
  whole (its `submitted` line came after the fact, marked with a note).

- 2026-12-08 23:0x-23:1x UTC · exec_8 (fix round, launch_2.md): recovery check rejects value continuations past the
  gold endpoint (`common.replay_status`, panel.py writes per-arm `status`); `make_prompt` checks the final prompt and trims
  deterministically (`fit_prompt`, gen rows carry `n_trimmed`); added fixtures to test_parser.py; scanned all 1,000
  prompts (`code/scan_prompts.py` → `results/prompt_scan.json`, 15 trimmed); one hash command (smoke start / gate /
  launch check); deleted the two obsolete launchers again; re-smoked E-0044-smoke9-tf5 (GPU 2, rc 0), gate passed →
  status ready · files changed: experiments/E-0044/{report.md, jobs.jsonl, code/common.py, code/panel.py, code/gen.py,
  code/test_parser.py, code/gate.py, code/smoke.sh, code/launch.sh, code/full.sh, code/scan_prompts.py (new),
  code/drive.sh + code/launch_full.sh (deleted), results/prompt_scan.json (new), results/smoke/* (smoke9 overwrites
  smoke8; smoke.md: exec_8 section prepended, gate section appended; smoke_code_hash.txt new),
  results/logs/E-0044-smoke9-tf5.log}. Nothing outside E-0044 changed. Note: smoke9's launch chain was backgrounded as a
  whole (pid 25761 is the subshell that ran the stamped job; its `submitted` line landed before its `launch` line).
- 2026-12-08 · exec_9: fixed launch_3.md issues 1-2 (replay_status exact-match → ok; value_span short hex run in the
  answer position), new fixtures, re-ran smoke (E-0044-smoke10-tf5, GPU 2) + gate; status ready, hash 60d2f12a… ·
  files changed: experiments/E-0044/{code/common.py, code/panel.py (docstring), code/test_parser.py, report.md,
  jobs.jsonl, results/smoke/*, results/logs/E-0044-smoke10-tf5.log} (nothing outside E-0044).

## Implementation choices (where the prereg leaves room)
- exec_7 FP16: the stack's `quant/awq_utils/auto_clip.apply_clip_asym` clamps the FP16 weight with the AWQ table's BF16
  clip bounds (table built in bf16); FP16 × BF16 type promotion returns float32, so 36 × 5 clipped linears (v, o, gate,
  up, down; q/k too when quantized) became float32. `common.sample` casts them back to torch.float16 after every build
  (count recorded per allocation in `gen_<a>.env.json`: 180 for alloc 0). BF16 bounds inside the FP16 range are exact in
  FP16; the pseudo-quantized values are rounded to FP16. The shared stack is not edited.
- exec_7 ta tie rule: global energy order, ties by (layer, head, pair) (no tie at the 272/273 boundary in this run).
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
**Full run (E-0044-full, GPU 2, 1,000 prompts, rc 0; PI from results/breakdown.json; verdict KILL, audit_2 pass).**
Registered rows: eligible 301 (299 excluding 5 smoke-reused prompts), d 0.197 [0.153, 0.243], targeted union recovery
0.217 [0.172, 0.264] < 0.5 -> kill. Arms: r1 = full FP16 key cache, r2 = FP16 W_q/W_k, r3 = both; ta/tb = byte-matched targeted restores.
| level | eligible/panel | d | union | r1 | r2 | r3 | r0 margin |
|---|---|---|---|---|---|---|---|
| budget 5.155 | 184/183 | 0.191 | 0.208 | 0.519 | 0.601 | 0.639 | 3.25 |
| budget 5.762 | 117/117 | 0.205 | 0.231 | 0.564 | 0.667 | 0.667 | 4.34 |
| type splice | 72 | 0.125 | 0.139 | 0.486 | 0.639 | 0.681 | 4.49 |
| type near_miss | 44 | 0.250 | 0.250 | 0.636 | 0.659 | 0.659 | 2.72 |
| type other | 184 | 0.212 | 0.239 | 0.533 | 0.614 | 0.636 | 3.58 |
| allocations (10) | 17-45 each | 0.00-0.35 | 0.06-0.35 | 0.35-0.68 | 0.40-0.81 | 0.45-0.81 | 2.3-6.6 |
| K-err layer 13/15/17/18/19/30 (n>=31) | 31-76 | 0.11-0.35 | 0.16-0.35 | 0.43-0.68 | 0.48-0.81 | 0.50-0.81 | |
Reading: no level reaches union 0.5 (max 0.355, allocation band_5.762_01). The q/k-weight restore (r2) recovers more than
the full key-cache restore (r1) at every budget and type, most on splices (0.64 vs 0.49): weight error in key formation,
not stored-key error, carries most of the copy-divergence signal (the registered rival). Splices are the least recoverable by
targeted key subspaces (union 0.14).

exec_9 smoke10: identical to smoke9 (item 2 splice: r0 `9`, r1 `8`, r2 `9`, r3 `8`, all bad; item 4 near_miss: r0 `f` bad, r1 `4` ok, r2 `6` bad, r3 `4` ok; disagree/union 0/0 and 1/1; n_cont 0 everywhere).
Full run not started. exec_8 smoke9 = smoke8's 2 events with identical tokens, logits and outcomes (table below); every
arm's replay is one token (n_cont 0): item 2 r0-r3 `bad` (wrong hex char), item 4 r1/r3 `ok`, r0/r2 `bad`. The new
past-endpoint rule did not fire in the smoke (no replay reached the gold endpoint).
 Smoke8 (alloc 0 = band_5.155_01, budget 5.155; 5 prompts, FP16 model base):
| level | prompts | eligible | panel | d | union | r0 | r1 | r2 | r3 | r0 gold lp | r0 margin |
|---|---|---|---|---|---|---|---|---|---|---|---|
| budget 5.155 / alloc 0 | 5 | 2 | 2 | 0.5 | 0.5 | 0.0 | 0.5 | 0.0 | 0.5 | -17.13 | 3.75 |
| type splice | – | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | -33.25 | 6.95 |
| type near_miss | – | 1 | 1 | 1 | 1 | 0 | 1 | 0 | 1 | -1.02 | 0.55 |
| K-err layer 18 | – | 2 | 2 | 0.5 | 0.5 | 0.0 | 0.5 | 0.0 | 0.5 | -17.13 | 3.75 |
Output types (5 prompts): 1 correct, 2 other_value (item 1 `68e46239-8099-4252-8d1d-9d8d8d8d8d8d`, item 3
`3de33edd-8d07-4786-9d8c-0c2cc0b5d000`: no shared prefix with gold, repeated-digit tails), 2 eligible divergences.
Generated length 35-39 tokens (value + `\n\nKey`). Under smoke6's BF16 base, item 0 was an eligible divergence; under FP16 it is correct.
- Event item 2 (splice, all arms lose): gold `c9ba104f-7719-4f87-b365-…`, generated `c9ba104f-7719-4f87-9e79-2bd82ee33333`;
  scored token "9" vs gold "b" (step 18). r0: "9" −0.001, "8" −6.95, gold "b" −33.2 (rank 5825); r1: "8" −0.06, gold −27.0;
  r2: "9" −0.67, "8" −0.73, gold −26.5; r3: "8" −0.39, gold −22.3. Largest relative K error layer 18 (0.399).
  ta/tb disagree 0, union 0.
- Event item 4 (near_miss, r1/r3 win, r0/r2 loss): gold `73573199-44c8-44f0-…`, generated `73573199-44c8-4f00-…`; scored
  "f" vs gold "4" (step 16). r0: "f" −0.47, "4" −1.02 (margin 0.55); r1: "4" −0.0, "f" −12.1; r2: "6" −0.48, "4" −0.98
  (wrong, a different wrong char); r3: "4" −0.008, "6" −4.88. ta/tb disagree 1, union 1.
In these 2 events the full key restore (r1) recovers the low-margin near-miss and not the high-margin splice, whose gold
character stays below rank 5,000 in every arm.

## Deviations from the prereg
- Recorded line: top-5 logits / gold token per arm are written for r0, r1, r2, r3 only; for ta/tb they would reveal which
  arm recovers (forbidden by the blinding rule). Does not change what the win / kill rows compare.

## Problems / what a fix round needs
- **score.py cannot score this prereg decisively on the full-results path as written** (launch_1.md issues 1-2; checked on
  a scratch copy of the smoke rows placed as `results/per_unit.jsonl`, deleted after; also re-run by `code/gate.py` into
  `results/smoke/gate.json`): the prereg registers `Units per arm: 1` with one aggregate unit "all" per decision row, and
  score.py adds a problem for every one-unit row on the full path → any promote / kill becomes **invalid** (smoke rows:
  invalid, 7 problems). With zero eligible events the d / union bounds are undefined, those rows have 0 units →
  units_short → **hold**, not the registered count kill. Neither can be fixed inside the experiment without changing the
  registered unit structure (per-unit rows whose mean equals a bootstrap bound do not exist). What the experiment does:
  the count row `eligible_events` is always written (also at zero events), and `results/registered_verdict.json` applies
  the prereg's rows literally (known-answer case C: zero events → kill [eligible_events] alone). Smallest fix (PI's call):
  either the PI reads `registered_verdict.json` for this feasibility check, or a prereg revision / kit change that accepts
  registered one-unit aggregate rows and lets a met count kill stand when the other rows are undefined.
- Old items (prereg row overlap → rev 5; n85 ECC error; Slurm queue / maintenance) are closed.

## Cleanup
- exec_9: nothing temporary created (test_parser ran with PYTHONDONTWRITEBYTECODE=1, no __pycache__). Overwritten by
  smoke10: `results/smoke/{raw,per_unit.jsonl,metrics.json,breakdown.json,outputs.jsonl,registered_verdict.json,
  score_out.txt,gate.json,known_answer/,test_parser.log,known_answer.log,smoke_code_hash.txt}`; smoke.md prepended. Kept: smoke10 log. No process of mine running (smoke10 ended rc 0).
- exec_8: deleted `code/drive.sh`, `code/launch_full.sh` (obsolete launchers, 6.5 KB, in git history; they changed the
  code hash), scratchpad `gate_out.json`. Overwritten by smoke9: `results/smoke/{raw,per_unit.jsonl,metrics.json,
  breakdown.json,outputs.jsonl,registered_verdict.json,score_out.txt,gate.json,known_answer/,test_parser.log}`. Kept:
  `results/prompt_scan.json` (≈150 KB, cited), smoke9 log. No `code/__pycache__` (PYTHONDONTWRITEBYTECODE=1). No process
  of mine is running (smoke9 ended rc 0; pid 25761 is a defunct zombie entry, no resources, GPU 2 at 0 MiB).
- exec_7: deleted my scratch dirs (scratchpad `e44score/` score.py fixtures ~20 KB, `diag/` dtype probe, `ka/` known-answer
  dry run, `qt/` quota test, `launch_smoke.sh`); the full-path score copy `results/smoke/_fullpath_tmp` is created and
  deleted by gate.py. Moved (kept, cited): exec_6's BF16 heads `results/heads/` → `results/heads_bf16_exec6/` (256 KB).
  Overwritten by smoke8: `results/smoke/{raw,per_unit.jsonl,metrics.json,breakdown.json,outputs.jsonl,score_out.txt,
  gate.json,known_answer/,smoke.md}`. Kept: `results/logs/E-0044-smoke7-tf5.log` (failed attempt, cited) and
  smoke8's log. No process of mine is running (smoke8 ended rc 0; smoke7's chain shell pid 4881 was killed by pid).
- Deleted: `code/__pycache__/` (python byte cache, 1 file, would change the code hash); my scratch known-answer dry run
  in the scratchpad (~150 KB); empty dirs `/SSD/actquant_rloop/E-0044/{runs,home}` (exec_4 staging leftovers);
  `code/drive.sh`, `code/launch_full.sh` (obsolete launchers, kept in git history).
- Overwritten: smoke5's `results/smoke/{raw,per_unit.jsonl,metrics.json,breakdown.json,outputs.jsonl,score_out.txt}` by smoke6
  (same pipeline; smoke5's log `results/logs/E-0044-smoke5-tf5.log` kept as the record of the heads run).
- Kept on purpose: `/SSD/actquant_rloop/E-0044/{nas,ssd}` (2.8 GB: tf5 tree with the AWQ table, freshness files, pile-10k;
  the full run reads them); `results/smoke/known_answer/` (152 KB, cited by smoke.md); `results/heads*`, `results/smoke_tf4_L40S/`
  (cited). No process of mine is running (smoke6 wrapper 7012 ended; pid 7000 is a defunct zombie entry of the launch shell, no resources, reaped by init).

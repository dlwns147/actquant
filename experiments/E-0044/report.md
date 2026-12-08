status: running     # running | smoke_pending | done | failed | infeasible | blocked

# Report E-0044

**Status (exec_5, 2026-12-09, gs15 container 5db169831d83):** Slurm is gone (D-040/041); exec_4 (tf5 port) left code/ ported but no report. `/NAS/SJ/actquant/search_tf5` is an empty clone here (only .git, no checkout), so the code now reads the tf5 tree exec_4 staged at `/SSD/actquant_rloop/E-0044/nas/actquant/search_tf5` (env E0044_SEARCH). Old-stack (4.51.3, L40S) heads + smoke moved to `results/heads_tf4_exec1/`, `results/smoke_tf4_exec1/`; heads + FP16 sanity + one-item smoke rerun on tf5 (local GPU).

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
- [ ] full run launched — not launched (gate).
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

## Breakdown and outputs
Not available (no full run). Smoke event (alloc 0, item 0): gold `2770db67-717a-493f-bc48-15938f6c276d`, generated
`2770db67-717a-492f-bc48-430c8f6c828c` (type other), scored token "2" (step 16); r0 top-5 "2" −0.13, "3" −2.13 (gold);
r1 "3" 0.0 (gold, next −19.3); r2 "3" −0.0002; r3 "3" 0.0; largest relative K error at layer 18 (0.40).

## Deviations from the prereg
- Recorded line: top-5 logits / gold token per arm are written for r0, r1, r2, r3 only; for ta/tb they would reveal which
  arm recovers (forbidden by the blinding rule). Does not change what the win / kill rows compare.

## Problems / what a fix round needs
1. Prereg predictions overlap (above) — PI revises the win row to `disagreement_d_upper95_headroom above 0`.
2. Node n85 had an uncorrectable GPU ECC error (smoke2); `code/launch_full.sh` excludes n85.
3. smoke3 (slurm 1749697) was pending at the end of this call; the next call should read `results/logs/E-0044-smoke3.log`,
   re-run score.py on results/smoke, and record the hash in smoke.md before launching.

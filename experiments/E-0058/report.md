status: running        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0058

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`, in experiments/E-0058):
**`8ae1cb3fc368b10c6673f9e44dfe4035178d70b66bf04c8ce3bfd346bacbac20`**. The smoke ran on this code (run
E-0058-smoke2, code_rev 8ae1cb3fc368b10c, rc 0). The full run is **not launched**: it waits for the pre-launch check
(`bash experiments/E-0058/code/launch.sh` starts one detached job, E-0058-full, on GPU 3: 32K, then 8K).

## Milestones
- [x] code written. All in experiments/E-0058/code/:
  - common58.py: copy of E-0057's common57.py with seed 58058, plus the weight-arm machinery.
  - e47_ref.py: copy of E-0057's.
  - manifest.py, exchange.py, run58.py, aggregate.py, sanity.py, known.py.
  - launch_one.sh, launch.sh, finalize.sh.
- [x] locked manifest (results/manifest.jsonl, sha256 be7d5fcc…):
  - 200 prompts per length, seed 58058, 64 records each.
  - Context tokens: 8K 7,430–8,106; 32K 31,925–32,574.
  - Gold position thirds f/m/l: 8K 77/58/65, 32K 73/66/61.
  - Overlap with E-0047 (264 prompts) and with E-0057 (400 prompts): zero text hashes and zero record keys.
- [x] byte exchange, locked before any generation (results/exchange.json, sha256 06e6e3e0…; see below).
- [x] sanity test: all pass (results/smoke/sanity.json; table in results/smoke/smoke.md).
- [x] smoke through the production scorer:
  - One complete six-arm pass at each length on GPU 3: **26.1 s per (8K, 32K) prompt pair** (16.5 s + 9.6 s). The
    limit is ≤ 144 s.
  - per_unit.jsonl has 36 lines; score.py shows no problems. Known-answer contrast: +0.125 as predicted.
- [ ] full run launched (waiting for the pre-launch check)
- [ ] done

## Byte exchange (results/exchange.json; computed before any generation)
- Producer inventory: 18 GDN layers × 4,096 rows (in_proj_qkv rows [0, 2048) → q, [2048, 4096) → k) = **73,728
  rows**.
  - Per row: W4 g128 costs 1,088 B (1,024 data + 16 groups × fp16 scale + min); BF16 costs 4,096 B. So each row
    restored adds **3,008 B**.
  - Full prodW adds **221,773,824 B** (shared weights, counted once).
- k8 increment covers keys of the 6 attention layers × 2 KV heads × 256 dims; KIVI G = R = 32. Tokens [0, ⌊(T−32)/32⌋·32)
  are quantized. The fp16 scale and min per channel and group are the same at 2 and 8 bits, so they cancel; the BF16
  residual is the same in both.

| rate | K bytes @2 bit (data / scales / residual) | K bytes @8 bit | k8 increment | prodW rows affordable | realized prodW_aff increment | gap | TESTABLE | saturated |
|---|---|---|---|---|---|---|---|---|
| 1 slot × 8K | 9,596,928 (6,266,880 / 3,133,440 / 196,608) | 28,397,568 | **18,800,640** | **6,250 (8.48 %)** | 18,800,000 | 640 B (< 1 row) | **yes** | no |
| 8 slots × 32K | 303,267,840 | 906,657,792 | **603,389,952** | 73,728 (100 %: all rows) | 221,773,824 | 381,616,128 B | **no** | **yes** |

- At 32K, k8's increment is 2.72× the full producer inventory. By the prereg's equal-spend rule, 32K's rescue
  comparison is therefore infeasible: it neither qualifies nor closes. Only **8K is testable**. AVAIL is still
  evaluated at both lengths. At 32K, prodW_aff = prodW (the same rows, so the same weights).
- Row ranking (results/row_ranking.jsonl, sha256 in exchange.json): relative RTN error, largest first.
  - Top error 0.206 (layer 0, q row 1,952). The 1 %, 10 % and 50 % ranks are at 0.143, 0.113 and 0.103.
  - The last selected row at 8K is at 0.1141.
  - 14 rows of layer 0 have zero error. They rank last and are not selected.
- Rows selected at 8K, by layer (q / k): every GDN layer contributes. The largest are layer 20 (253 / 427),
  layer 0 (354 / 246), layer 18 (195 / 368), layer 22 (275 / 268) and layer 21 (148 / 314). In all: 2,796 q rows and
  3,454 k rows (counts in exchange.json `rows_by_layer`).

## Calls
- 2026-12-09 · exec_1 · implemented E-0058 up to `ready`.
  - Steps: manifest, byte exchange (E-0058-exchange failed on a config attribute and was fixed; E-0058-exchange2 rc 0),
    sanity, smoke (E-0058-sanity, E-0058-smoke, then on the final code E-0058-smoke2, all GPU 3, rc 0), known-answer
    contrast, score.py. launch.sh and finalize.sh written; nothing launched.
  - Files changed: only inside experiments/E-0058/: code/*, results/{manifest.jsonl, manifest.sha256,
    manifest_check.json, exchange.json, exchange.sha256, row_ranking.jsonl, smoke/, logs/}, jobs.jsonl, report.md.
  - No file outside the experiment was changed. search_tf5 is imported unchanged; E-0057's and E-0047's files were
    only read.

## Breakdown and outputs
Smoke only (n = 1 per length; no result). Every one of the 12 rows is correct. Signals at the first answer token:

| arm | 8K margin | 8K gold first log-p | 32K margin | 32K gold first log-p | mean key err at query (6 att layers), 8K / 32K | mean stored-K err, 8K / 32K |
|---|---|---|---|---|---|---|
| fp | 8.00 | −0.003 | 7.94 | −0.00 | 0 / 0 | 0 / 0 |
| b0 | 5.50 | −0.020 | 3.12 | −0.14 | 0.289 / 0.301 | 0.400 / 0.411 |
| k8 | 6.19 | −0.013 | 3.62 | −0.16 | 0.276 / 0.299 | 0.289 / 0.311 |
| prodW | 4.12 | −0.08 | 1.50 | −0.79 | 0.300 / 0.315 | 0.397 / 0.409 |
| attnQK | 6.88 | −0.01 | 1.62 | −0.88 | 0.273 / 0.305 | 0.386 / 0.392 |
| prodW_aff | 5.06 | −0.03 | 1.50 (= prodW) | −0.79 | 0.299 / 0.315 | 0.399 / 0.409 |

- These are n = 1 readings and are no evidence either way.
- What the run records per prompt and arm:
  - the answer, generated ids and token count, stop token, failure type and splice subtype;
  - the parsed record and its document-rank distance to the gold;
  - margin, gold first-token log-prob and top-5;
  - per attention layer, the relative key error at the query position and of the whole stored K (both vs fp);
  - per GDN layer, the relative state error at the query position.
- summary.md gives the breakdown by length × arm × failure type × position third × wrong-record rank distance.

## Deviations from the prereg / implementation facts
- Prefill is B=1 in 1,024-token calls in every arm. E-0057 used 64-token calls; the chunk size is not registered.
  - KV stays BF16 during the prefill. KIVI is applied at the end-of-prefill snapshot and after every later call,
    exactly as E-0047 / E-0057 kv2 did.
  - b0 and k8 share one W4 prefill: k8 runs on a clone. They differ only in key bits, which apply after the prefill.
  - This does not change what the rows compare.
- attnQK restores the whole q_proj and k_proj of the 6 attention layers to BF16. Qwen3.5's q_proj outputs the query
  and the attention output gate (4,096 rows); both halves are restored, because q_proj is the module "W_q".
- The conv1d weights are not nn.Linear, so they stay BF16 in every arm. That matches "conv weights stay as in b0".
  in_proj_z / b / a and out_proj are W4 in every non-fp arm (and stay W4 in prodW).
- The byte model assumes an fp16 scale and an fp16 min per group, and nominal T = 8,192 / 32,768 (not the prompt's
  own length). Both were fixed in exchange.py before generation.
- The per_unit `by` factors are length and gold position (thirds). Failure type and the named record vary by arm, so
  they are in summary.md / summary.json, not in `by`.
- The rescue comparison is testable only at 8K, because 32K is saturated. This was decided by the pre-generation
  exchange, as the prereg's equal-spend rule says.

## Problems / what a fix round needs
- None known.
- The run's GPU is shared: launch.sh refuses to start if GPU 3 has ≥ 1 GB in use.
- After the job ends, run `bash experiments/E-0058/code/finalize.sh`, then
  `python scripts/score.py experiments/E-0058 --out experiments/E-0058/verdict.json`. The verdict of record is
  results/registered_verdict.json.

## Cleanup
- Deleted:
  - code/__pycache__ (< 1 MB);
  - the rev-910864fd smoke outputs (results/smoke/raw, results/smoke/known: < 3 MB; regenerated by smoke2);
  - results/smoke/aggregate.log (stale; smoke2's log holds the same output).
- No process left running. GPU 3 has no process of this call.
- Kept on purpose:
  - results/row_ranking.jsonl (7.1 MB; the locked answer-free ranking that exchange.json hashes);
  - results/smoke/ (2.6 MB; audit);
  - all logs in results/logs/ (jobs.jsonl points to them).

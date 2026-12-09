status: done           # running | smoke_pending | ready | done | failed | infeasible | blocked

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

## Breakdown and outputs (full run; results/summary.md, registered_verdict.json; audit_1 pass, KILL)
Result (PI, 12-09): registered KILL. 8K (the only equal-spend-testable length): b0 excess wrong records +5 / 200 [1, 10];
too few events (5) for the discordance rule to say anything about producer rows vs stored K (auditor: event-limited).
32K: +16 [8, 25], producer inventory too small for equal spend (saturated). Descriptive, 32K: of b0's 19 wrong records,
k8 (stored K 2 -> 8 bit) rescues 15, attnQK 12, prodW / prodW_aff 11, and prodW adds 7 new wrong records vs k8's 1;
margin b0 4.29 -> k8 5.10, prodW 4.22. Stored-K error drops 0.395 -> 0.291 under k8 while the key-error at attention
layers stays 0.30: the rescue comes from the cache, not from better-formed keys. C-0149 parked (not refuted).

| cell | n | correct | wrong_record | malformed (splice) | stops cap/eos/nl | mean n_gen | mean margin | mean gold first lp | wrong by position f/m/l | wrong rank dist | mean key err q (att layers) | mean stored-K err | mean state err q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp@8k | 200 | 200 | 0 | 0 (0) | 0/200/0 | 4.0 | 8.85 | -0.01 | 0/0/0 | {} | 0.0000 | 0.0000 | 0.0000 |
| b0@8k | 200 | 193 | 5 | 2 (1) | 0/200/0 | 4.0 | 5.20 | -0.23 | 2/0/3 | {'-1': 1, '+2-3': 2, '+>10': 1, '+1': 1} | 0.3060 | 0.3912 | 0.2630 |
| prodW@8k | 200 | 192 | 8 | 0 (0) | 0/200/0 | 4.0 | 5.05 | -0.24 | 2/1/5 | {'-4-10': 2, '-1': 4, '+2-3': 1, '+1': 1} | 0.3033 | 0.3876 | 0.2498 |
| attnQK@8k | 200 | 190 | 9 | 1 (1) | 0/200/0 | 4.0 | 5.00 | -0.30 | 3/2/4 | {'-2-3': 1, '-1': 4, '->10': 1, '+2-3': 1, '+1': 1, '+>10': 1} | 0.2860 | 0.3757 | 0.2586 |
| k8@8k | 200 | 194 | 6 | 0 (0) | 0/200/0 | 4.0 | 5.81 | -0.17 | 3/1/2 | {'-2-3': 1, '-1': 3, '+1': 1, '+4-10': 1} | 0.2936 | 0.2784 | 0.2596 |
| prodW_aff@8k | 200 | 189 | 9 | 2 (0) | 0/200/0 | 4.0 | 5.30 | -0.22 | 3/2/4 | {'-4-10': 2, '-2-3': 1, '-1': 2, '+2-3': 1, '+1': 2, '+>10': 1} | 0.3058 | 0.3904 | 0.2607 |
| fp@32k | 200 | 197 | 3 | 0 (0) | 0/200/0 | 4.0 | 8.06 | -0.03 | 1/1/1 | {'+4-10': 1, '+1': 1, '-1': 1} | 0.0000 | 0.0000 | 0.0000 |
| b0@32k | 200 | 181 | 19 | 0 (0) | 0/200/0 | 4.0 | 4.29 | -0.43 | 5/8/6 | {'->10': 2, '-1': 5, '+>10': 4, '+1': 5, '-2-3': 2, '-4-10': 1} | 0.3141 | 0.3953 | 0.2767 |
| prodW@32k | 200 | 183 | 15 | 2 (1) | 0/200/0 | 4.0 | 4.22 | -0.45 | 5/6/4 | {'+>10': 4, '-1': 4, '+4-10': 2, '-2-3': 2, '-4-10': 1, '->10': 1, '+1': 1} | 0.3126 | 0.3939 | 0.2659 |
| attnQK@32k | 200 | 188 | 12 | 0 (0) | 0/200/0 | 4.0 | 4.45 | -0.32 | 2/4/6 | {'-1': 5, '+2-3': 1, '-2-3': 2, '+>10': 2, '+1': 1, '-4-10': 1} | 0.2925 | 0.3789 | 0.2709 |
| k8@32k | 200 | 195 | 5 | 0 (0) | 0/200/0 | 4.0 | 5.10 | -0.19 | 0/2/3 | {'-1': 3, '+>10': 1, '-2-3': 1} | 0.3016 | 0.2907 | 0.2712 |
| prodW_aff@32k | 200 | 183 | 15 | 2 (1) | 0/200/0 | 4.0 | 4.22 | -0.45 | 5/6/4 | {'+>10': 4, '-1': 4, '+4-10': 2, '-2-3': 2, '-4-10': 1, '->10': 1, '+1': 1} | 0.3126 | 0.3939 | 0.2659 |

| length | n | net b0-fp | [250th, 9750th] | AVAIL | rescues aff/k8/prodW/attnQK | DISC (aff-only, k8-only) | testable | decision |
|---|---|---|---|---|---|---|---|---|
| 8k | 200 | 5 | [1, 10] | False | 2/3/3/2 | 1 (0, 1) | True | closes |
| 32k | 200 | 16 | [8, 25] | False | 11/15/11/12 | 4 (0, 4) | False | saturated (equal-spend contrast infeasible: neither qualifies nor closes) |

Verdict: KILL; parked for lack of events: False

New errors (b0 correct -> arm wrong / malformed):
- 8k: {"prodW_aff": {"newly_wrong": 6, "newly_malformed": 1, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}, "k8": {"newly_wrong": 3, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 1}, "prodW": {"newly_wrong": 6, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}, "attnQK": {"newly_wrong": 6, "newly_malformed": 1, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}}
- 32k: {"prodW_aff": {"newly_wrong": 7, "newly_malformed": 2, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 2}, "k8": {"newly_wrong": 1, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 0}, "prodW": {"newly_wrong": 7, "newly_malformed": 2, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 2}, "attnQK": {"newly_wrong": 5, "newly_malformed": 0, "b0_wrong_to_malformed": 0, "b0_wrong_to_other_wrong": 3}}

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

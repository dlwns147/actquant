# E-0044 smoke — fix round exec_9 (launch_3.md issues; gs15 container 163f1ef530de, RTXPro6000, tf5 stack)

Run **E-0044-smoke10-tf5** (`code/smoke.sh`, GPU 2, pid 30738, rc 0, log `results/logs/E-0044-smoke10-tf5.log`) on code
hash **60d2f12a584a14acfbd157fa485bfdb4b8ec31ac3172b7fe437894c646755359** (hash command, inside experiments/E-0044:
`find code -type f -not -path '*/__pycache__/*' | sort | xargs sha256sum | sha256sum`). smoke-start hash
(`smoke_code_hash.txt`) = gate.json `code_hash` = launch-tree hash = 60d2f12a…. Supersedes smoke9 (f41ad280…).

Changes since smoke9 (launch_3.md):
1. `common.replay_status`: returns `ok` as soon as the current token reaches the wrong-character position w and every
   emitted value char matches gold, **including a token that completes the gold value exactly** (no extra greedy step).
   The overrun check (value char at the gold endpoint → `bad`) only sees characters of that same token (panel.py stops
   at the first non-`short` status; before it the text ended at or before w < endpoint). Exact-match fixture now expects `ok`.
2. `common.value_span(text, key, answer)`: a digit-free hex run shorter than 8 chars is a value when it is in the answer
   position (only whitespace / quotes before it, a non-alphanumeric char or text end after it) and its first >= 4 chars
   equal gold's. Prose checks kept. `detect_event` passes the gold answer.

## exec_9 checks
| check | expected | tolerance | actual |
|---|---|---|---|
| replay_status `…ab` gold: exact `ab` (no next char) | ok | exact | ok |
| `abc`, `ab-` (from before w: `ab-`, `abf` in one token) | bad | exact | bad, bad, bad |
| `ab"`, `ab\n`, EOS after `ab`, before w, wrong at w, nothing emitted | ok, ok, ok, short, bad, bad | exact | same |
| gold `abcdf…`: ` abcde`, ` "abcde"`, ` abcde\n` | divergence, parsed abcde, prefix 4 | exact | same (eligible, ext tokens `d`,`df`… ) |
| gold `abcdf…`: replay prefix ` ab`+`cd`, next `e` | divergence, eligible, `f` in gold_ext_tokens | exact | scored step 2, eligible, ext [`f`, `fb`] |
| ` abcd` / full gold / ` abcdeg` / ` abc` | truncated / correct / malformed / malformed | exact | same |
| prose ` The decade faced a bad cafe.`, ` I cannot find it.`, ` faced` (gold not `face…`) | malformed | exact | malformed |
| earlier fixtures (correct, splice, near_miss, wrong_record, truncated, echoed key, fit_prompt) | unchanged | exact | PARSER_OK |
| FP16 sanity (`results/heads`) | 0 events | exact | 0 / 20 |
| r0 replay reproduces the generated token | ≥ 0.99 | — | 2/2 = 1.00 |
| known-answer A / B / C | d 0.375 / 0 / kill [eligible_events] alone | exact | same (KNOWN_ANSWER_OK) |
| score.py on results/smoke | value on every win/kill row, problems [] | — | yes; problems [], lock_ok true; gate passed |
| smoke10 events vs smoke9 | same 2 events and outcomes | exact | item 2 (splice) r0-r3 bad; item 4 (near_miss) r1/r3 ok, r0/r2 bad; all n_cont 0 |

Known-answer contrast (unchanged code path, re-run in smoke10): case A ta/tb differ by a known amount, pooled d = 0.375 =
|rec(ta) − rec(tb)| (sign: all disagreements favour ta), headroom 0.27 − d_upper95 as reported; case B identical arms d = 0.

---
(previous smoke record follows)

# E-0044 smoke — fix round exec_8 (launch_2.md issues; gs15 container 163f1ef530de, RTXPro6000, tf5 stack)

Run **E-0044-smoke9-tf5** (`code/smoke.sh`, GPU 2, pid 25761, rc 0, 1796771169 → 1796771244, log
`results/logs/E-0044-smoke9-tf5.log`) on code hash **f41ad280cb011235e9d97554c6e9e11141de746dc39dd37ab9d6e8e69c1c065c**.
**The one hash command** (smoke.sh, gate.py, launch.sh, full.sh; run inside experiments/E-0044):
`find code -type f -not -path '*/__pycache__/*' | sort | xargs sha256sum | sha256sum`.
smoke.sh records it at its start (`results/smoke/smoke_code_hash.txt` = f41ad280…), gate.py recomputes it after the
smoke and fails if they differ (gate.json `code_hash` = `smoke_code_hash` = f41ad280…), and launch.sh refuses to start
unless the launch tree's hash equals a passing gate.json's hash (exit 4). Supersedes smoke8 (code ca46883f…).

Why launch_2 saw b058ac8f… vs ca46883f…: two obsolete launchers deleted by exec_6 (`code/drive.sh`, `code/launch_full.sh`,
tracked in git) were back in code/ at launch_2 time; with them the tree hashes to b058ac8f…, without them to ca46883f…
(smoke8's tree). exec_8 deleted them again; the launch tree now is exactly the 15 files smoke9 ran on.

Changes since smoke8 (launch_2.md):
1. `common.replay_status` (moved from `panel.check`): a value character (hex or `-`) at the gold endpoint index → `bad`
   (e.g. gold ends `ab`, replay emits `abc`); a delimiter after the complete value → `ok`; a replay ending exactly at
   the gold endpoint is `short` (one more greedy step decides) unless the token was EOS / `<|im_end|>` (→ `ok`).
   panel.py writes `status` per arm (r0-r3).
2. `common.make_prompt` → `fit_prompt`: the final prompt with its selected query is re-encoded; while > 16,284 tokens the
   last non-gold record is dropped (deterministic), the gold record is asserted kept, `n_trimmed` recorded (gen rows
   carry it). No assertion abort. Untrimmed prompts are byte-identical to before (same RNG use).
   `code/scan_prompts.py` (CPU, tokenizer) over all 1,000 registered prompts (`results/prompt_scan.json`): **15 prompts
   need a trim of 1 record** (allocs 1,2,4,5,6,7,8,9; none in alloc 0) — each of them would have aborted its shard
   under smoke8's code; token range after fit 16,205-16,284. Alloc 0 items 0-19 (FP16 sanity + smoke) are not
   trimmed, so `results/heads/` (FP16 sanity prompts) and smoke prompts are unchanged.
3. Hash reconciled (above).

## exec_8 checks
| check | expected | tolerance | actual |
|---|---|---|---|
| replay_status fixtures (`test_parser.py`): `…ab` gold; `abc`, `ab-` | bad | exact | bad, bad |
| `ab"`, `ab\n`, `ab`+EOS / `ab` (no next char) / before w / wrong at w / nothing emitted | ok / short / short / bad / bad | exact | ok, ok, ok / short / short / bad / bad |
| fit_prompt forced trims (cap = full − 100, gold at 59, 58, 0, 30 of 60) | gold kept, ≤ cap, deterministic, order kept; no trim when it fits | exact | all pass (2 records dropped each) |
| registered prompts needing a trim | any count, no abort | — | 15 / 1,000 (1 record each) |
| FP16 sanity (`results/heads`, unchanged prompts) | 0 events | exact | 0 / 20 |
| r0 replay reproduces the generated token | ≥ 0.99 | — | 2/2 = 1.00 |
| known-answer A / B / C (`results/smoke/known_answer/`) | d 0.375 / 0 / kill [eligible_events] alone | exact | same (KNOWN_ANSWER_OK) |
| score.py on results/smoke | value on every win/kill row, problems [] | — | yes; problems [], lock_ok true |
| smoke-start hash = gate hash = launch-tree hash | equal | exact | f41ad280… ×3 |

Smoke9 panel (same 2 events as smoke8, identical outcomes): item 2 splice — r0 `9` bad, r1 `8` bad, r2 `9` bad, r3
`8` bad (gold `b` rank 5,825 / 8,962 / 6,149 / 7,996), disagree 0, union 0; item 4 near_miss — r0 `f` bad (gold `4`
lp −1.02, rank 1), r1 `4` ok (lp −0.0), r2 `6` bad, r3 `4` ok (lp −0.008), disagree 1, union 1. n_cont 0 in every arm.
Known-answer contrast for the registered difference (unchanged code path, rerun by smoke9): case A d = 0.375 expected
and reported (rec(ta) − rec(tb) = +0.375 ≤ d), case B d = 0, case C zero events → kill [eligible_events] alone.

---
(exec_7 record below, kept for the audit trail; its hash ca46883f… is superseded.)

# E-0044 smoke — fix round exec_7 (gs15 container 163f1ef530de, RTXPro6000, transformers-5 stack, fake-quant KIVI + ThinK)

Run **E-0044-smoke8-tf5** (`code/smoke.sh`, GPU 2, pid 8036, rc 0, 1796767892 → 1796767969, log
`results/logs/E-0044-smoke8-tf5.log`) on code hash **ca46883f10f23f8a75814f61289ce5e24b0d8e121d78d72ab5e2911afbdf7010**
(`find code -type f | sort | xargs sha256sum | sha256sum` inside experiments/E-0044, no `code/__pycache__`: jobs run with
PYTHONDONTWRITEBYTECODE=1). It supersedes E-0044-smoke6-tf5 (exec_6, code f979ca36…, BF16 model, per-head ta quota) and
E-0044-smoke7-tf5 (this call, rc 1: heads + FP16 sanity ran, then the new FP16 assert in `common.sample` stopped gen —
see "FP16" below; its heads were reused by smoke8 because heads.py did not change between the two).

Changes since smoke6 (launch_1.md issues): ta = global top-272 (layer, kv head, pair) by energy; FP16 (torch.float16)
model for head identification, the FP16 sanity, generation, references and restores; detect_event rejects exhausted
parsed prefixes (label `truncated`) and requires the mismatch inside both values; select_panel reconciles quota excess and
deficit (minimum one, total asserted <= 300); aggregate.py writes `registered_verdict.json` (prereg rows applied as written).

## Sanity test (prereg Sanity line)
| check | expected | tolerance | actual |
|---|---|---|---|
| FP16 (torch.float16, no compression) model, 20 fresh prompts (alloc 0 items 0-19): divergence events | 0 | exact | **0** (20/20 correct; `results/heads/fp16_sanity_summary.json`, model_dtype torch.float16) — pass |
| r0 replay reproduces the generated token at the divergent step | >= 99% of events | >= 0.99 | **2/2 = 1.00** on the smoke events — pass |
| parser / prompt fixtures (`code/test_parser.py`, now incl. 3 truncated-prefix cases and a last-character mismatch) | PARSER_OK | exact | PARSER_OK |
| prompt freshness vs E-0022 / E-0029 panels (1,202 old hashes) | 0 overlap | exact | hash_overlap 0, key_overlap 0 |
| panel quota reconcile (`E0044_QUOTA_TEST=1 select_panel.py`, run by hand) | total = min(300, events), >= 1 per nonempty | exact | [100,100,100,94,1×6] → [74,75,75,70,1×6] = 300; [500,1×9] → 291+9 = 300; [31×10] → 30×10; pass |
| all model parameters torch.float16 after each build (`common.sample` assert) | {float16} | exact | {float16} after casting 180 AWQ-clipped linears back from float32 (`gen_0.env.json`) |

## Heads (regenerated in FP16, `results/heads/heads.json`)
17 positional KV heads, the same set as the BF16 run (`results/heads_bf16_exec6/`) and the tf4 run. tb = 17 × 16 = 272
units. ta (new rule) = global top-272 entries by energy: they sit in 175 distinct KV heads (≤ 13 pairs in one head), pair
indices 18-63 (none in the top-25%-frequency pairs 0-15), ta ∩ tb = 0, energy of ta's last 73.771 vs the 273rd 73.757.
175 of the 272 new ta units were in exec_6's per-head-quota ta.

## Production scorer on 1 allocation (band_5.155_01), items 0-4 (stop after 2 eligible events)
- gen: item 0 correct, 1 other_value, 2 divergence (splice, eligible), 3 other_value, 4 divergence (near_miss, eligible).
  (Under BF16 in smoke6, item 0 was an eligible divergence; under FP16 it is correct.)
- panel: 2 events, all arms: 13.7 s / 12.8 s per event, 39 s with setup.
- `results/smoke/per_unit.jsonl`, `metrics.json`, `breakdown.json`, `outputs.jsonl`, `registered_verdict.json` written.
  d = 0.5, union = 0.5, r0 0.0, r1 0.5, r2 0.0, r3 0.5 (2 events, 400 bootstrap resamples in the smoke; 4,000 in the full run).
- `python scripts/score.py experiments/E-0044 --results results/smoke`: every win / kill row has a value, `problems: []`,
  lock_ok true (`score_out.txt`; rows in the gate section below). The verdict on 2 events is kill by the eligible_events
  row, by construction of a smoke.

## Known-answer contrast (`code/known_answer.py`, output `results/smoke/known_answer/known_answer.json`)
Synthetic events (no model) through the production `aggregate.py`, 2 allocations x 4 panel events, equal count weights.
The registered quantity is the unsigned disagreement d = P(exactly one of ta / tb recovers), which bounds
|rec(ta) - rec(tb)|; headroom = 0.27 - d_upper95.
| case | constructed ta / tb | expected d | reported d | true rec(ta)-rec(tb) | d 95% CI | headroom | union exp / rep | registered rows |
|---|---|---|---|---|---|---|---|---|
| A (arms differ) | a0: 1100 / 0100, a1: 1110 / 0010 | 0.375 | 0.375 | +0.375 (<= d; d carries no sign) | [0.0625, 0.75] | -0.48 = 0.27 - 0.75 | 0.625 / 0.625 | kill [eligible_events] (8 < 100) |
| B (arms equal) | ta = tb on all events | 0 | 0 | 0 | [0, 0] | 0.27 | 0.5 / 0.5 | kill [eligible_events, disagreement_d_upper95] |
| C (zero events, new) | no eligible event | — | undefined (no d / union rows written) | — | — | — | — | kill [eligible_events] alone |
All three pass (KNOWN_ANSWER_OK).

## score.py on the full-results path (launch_1.md issues 1-2; scratch copy, deleted)
The smoke rows copied as `results/per_unit.jsonl` of a scratch experiment (prereg.md + prereg.lock copied): score.py
returns **invalid** — 7 problems "…/all has 1 unit in the full run: one aggregate row gives no interval" (one per decision
row), so any promote / kill on the registered one-unit aggregates becomes invalid. A zero-event fixture (eligible_events 0,
no d / union rows) returns **hold** (the four bound rows have 0 units → units_short), not the registered count kill.
The experiment cannot change either without changing the registered unit structure; it writes the literal reading of the
rows to `results/registered_verdict.json` (see report.md Problems).

## gs15 / tf5 smoke gate (code/gate.py, 2026-12-08T22:13:35)
- passed: **True** []
- code hash ca46883f10f23f8a75814f61289ce5e24b0d8e121d78d72ab5e2911afbdf7010
- FP16 sanity: 0 events / 20 prompts (expected 0, exact); backend {'transformers': '5.26.0', 'torch': '2.11.0+cu128', 'cuda': '12.8', 'TF5': True, 'attn': 'sdpa451', 'attn_implementation': 'sdpa', 'hub_kernels': False, 'gpu': 'NVIDIA RTX PRO 6000 Blackwell Server Edition', 'gs15_gpus': None}
- r0 reproduces: 1.0 on 2 smoke events (threshold >= 0.99)
- score.py verdict kill, problems []
  - win eligible_events: 2.0 (not met)
  - win disagreement_d_lower95: 0.0 (not met)
  - win disagreement_d_upper95_headroom: -0.73 (not met)
  - win union_recovery_upper95: 1.0 (met)
  - kill eligible_events: 2.0 (met)
  - kill disagreement_d_upper95: 1.0 (not met)
  - kill union_recovery_upper95: 1.0 (not met)
- same rows through score.py's FULL-results path (scratch copy as results/, deleted): verdict invalid, 7 problems (['eligible_events/all has 1 unit in the full run: one aggregate row gives no interval; register and write per-unit rows'] ...), short {}
- prereg rows applied as written (code/aggregate.py -> registered_verdict.json): kill ['eligible_events']

## gs15 / tf5 smoke gate (code/gate.py, 2026-12-08T23:07:35)
- passed: **True** []
- code hash f41ad280cb011235e9d97554c6e9e11141de746dc39dd37ab9d6e8e69c1c065c (smoke start f41ad280cb011235e9d97554c6e9e11141de746dc39dd37ab9d6e8e69c1c065c; `find code -type f -not -path '*/__pycache__/*' | sort | xargs sha256sum | sha256sum` inside experiments/E-0044)
- FP16 sanity: 0 events / 20 prompts (expected 0, exact); backend {'transformers': '5.26.0', 'torch': '2.11.0+cu128', 'cuda': '12.8', 'TF5': True, 'attn': 'sdpa451', 'attn_implementation': 'sdpa', 'hub_kernels': False, 'gpu': 'NVIDIA RTX PRO 6000 Blackwell Server Edition', 'gs15_gpus': None}
- r0 reproduces: 1.0 on 2 smoke events (threshold >= 0.99)
- score.py verdict kill, problems []
  - win eligible_events: 2.0 (not met)
  - win disagreement_d_lower95: 0.0 (not met)
  - win disagreement_d_upper95_headroom: -0.73 (not met)
  - win union_recovery_upper95: 1.0 (met)
  - kill eligible_events: 2.0 (met)
  - kill disagreement_d_upper95: 1.0 (not met)
  - kill union_recovery_upper95: 1.0 (not met)
- same rows through score.py's FULL-results path (scratch copy as results/, deleted): verdict invalid, 7 problems (['eligible_events/all has 1 unit in the full run: one aggregate row gives no interval; register and write per-unit rows'] ...), short {}
- prereg rows applied as written (code/aggregate.py -> registered_verdict.json): kill ['eligible_events']

## gs15 / tf5 smoke gate (code/gate.py, 2026-12-08T23:12:30)
- passed: **True** []
- code hash 60d2f12a584a14acfbd157fa485bfdb4b8ec31ac3172b7fe437894c646755359 (smoke start 60d2f12a584a14acfbd157fa485bfdb4b8ec31ac3172b7fe437894c646755359; `find code -type f -not -path '*/__pycache__/*' | sort | xargs sha256sum | sha256sum` inside experiments/E-0044)
- FP16 sanity: 0 events / 20 prompts (expected 0, exact); backend {'transformers': '5.26.0', 'torch': '2.11.0+cu128', 'cuda': '12.8', 'TF5': True, 'attn': 'sdpa451', 'attn_implementation': 'sdpa', 'hub_kernels': False, 'gpu': 'NVIDIA RTX PRO 6000 Blackwell Server Edition', 'gs15_gpus': None}
- r0 reproduces: 1.0 on 2 smoke events (threshold >= 0.99)
- score.py verdict kill, problems []
  - win eligible_events: 2.0 (not met)
  - win disagreement_d_lower95: 0.0 (not met)
  - win disagreement_d_upper95_headroom: -0.73 (not met)
  - win union_recovery_upper95: 1.0 (met)
  - kill eligible_events: 2.0 (met)
  - kill disagreement_d_upper95: 1.0 (not met)
  - kill union_recovery_upper95: 1.0 (not met)
- same rows through score.py's FULL-results path (scratch copy as results/, deleted): verdict invalid, 7 problems (['eligible_events/all has 1 unit in the full run: one aggregate row gives no interval; register and write per-unit rows'] ...), short {}
- prereg rows applied as written (code/aggregate.py -> registered_verdict.json): kill ['eligible_events']

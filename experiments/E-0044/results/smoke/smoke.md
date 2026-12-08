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

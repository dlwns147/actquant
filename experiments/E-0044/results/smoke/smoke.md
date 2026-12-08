# E-0044 smoke — revision 6 (gs15 container, RTXPro6000, transformers-5 stack, fake-quant KIVI + ThinK path)

Run **E-0044-smoke6-tf5** (`code/smoke.sh`, GPU 2, pid 7000/7012, rc 0, 1796765296 → 1796765363, log
`results/logs/E-0044-smoke6-tf5.log`) on code hash **f979ca3647659de69ec69589a70c0b82cc9c2e31fcb202c6e227358115c9c2df**
(`find code -type f | sort | xargs sha256sum | sha256sum` inside experiments/E-0044, `code/__pycache__` removed first:
python creates it at run time). It supersedes E-0044-smoke5-tf5 (exec_5, same pipeline, but its freshness check silently
skipped the two E-0022 hash files: 328 old hashes instead of 1,202; fixed in select_panel.py, now an error when missing).
The FP16 head identification + FP16 sanity in `results/heads/` were produced by smoke5 (tf5, sdpa) and are reused
(heads.py unchanged since). Older stacks: `results/smoke_tf4_L40S/`, `results/heads_tf4_L40S/`.

## Sanity test (prereg Sanity line)
| check | expected | tolerance | actual |
|---|---|---|---|
| FP16 model (no compression), 20 fresh prompts (alloc 0 items 0-19): divergence events | 0 | exact | **0** (20/20 correct; `results/heads/fp16_sanity_summary.json`) — pass |
| r0 replay reproduces the generated token at the divergent step | >= 99% of events | >= 0.99 | **2/2 = 1.00** on the smoke events (full-panel value in metrics.json) — pass |
| parser / prompt fixtures (`code/test_parser.py`) | PARSER_OK | exact | PARSER_OK |
| prompt freshness vs E-0022 / E-0029 panels (1,202 old hashes) | 0 overlap | exact | hash_overlap 0, key_overlap 0 |

## Production scorer on 1 allocation (band_5.155_01), items 0-2 (stop after 2 eligible events)
- gen: item 0 divergence (eligible), item 1 other_value (not eligible: no shared prefix), item 2 divergence (eligible).
- panel: 2 events, 6 arms each (r0 r1 r2 r3 + blinded ta/tb indicators): 12.5 s / 12.1 s per event, 37 s with setup.
- `results/smoke/per_unit.jsonl`, `metrics.json`, `breakdown.json`, `outputs.jsonl` written. d = 0.5, union = 0.5,
  r0 0.0, r1 1.0, r2 1.0, r3 1.0 (2 events, 400 bootstrap resamples in the smoke; 4,000 in the full run).
- `python scripts/score.py experiments/E-0044 --results results/smoke`: every win / kill row has a value, `problems: []`,
  lock_ok true (output in `score_out.txt`, rows in the gate section below). The verdict on 2 events is meaningless (kill by
  the eligible_events row, by construction of a smoke).

## Known-answer contrast (`code/known_answer.py`, output `results/smoke/known_answer/known_answer.json`)
Synthetic events (no model) through the production `aggregate.py`, 2 allocations x 4 panel events, equal count weights.
The registered quantity is the unsigned disagreement d = P(exactly one of ta / tb recovers), which bounds
|rec(ta) - rec(tb)|; headroom = 0.27 - d_upper95.
| case | constructed ta / tb | expected d | reported d | true rec(ta)-rec(tb) | d 95% CI | headroom | union exp / rep |
|---|---|---|---|---|---|---|---|
| A (arms differ) | a0: 1100 / 0100, a1: 1110 / 0010 | 0.375 | 0.375 | +0.375 (<= d, sign not recorded by d) | [0.0625, 0.75] | -0.48 = 0.27 - 0.75 | 0.625 / 0.625 |
| B (arms equal) | ta = tb on all events | 0 | 0 | 0 | [0, 0] | 0.27 | 0.5 / 0.5 |
Both cases pass exactly (KNOWN_ANSWER_OK): d has the predicted size, is unsigned (case A's +0.375 advantage gives the
same d as a -0.375 one would), and case B meets the kill row `d_upper95 < 0.15`.

## gs15 / tf5 smoke gate (code/gate.py, 2026-12-08T21:30:01)
- passed: **True** []
- code hash f979ca3647659de69ec69589a70c0b82cc9c2e31fcb202c6e227358115c9c2df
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

# E-0118 p7 rules (written 2026-12-14 ~10:00 KST, before the A0 screen rows and before any arm row exist; the screen / smoke jobs were still queued)

## Items
- RULER, seed 106106, items118p7.py (= E-0106 items106.ruler + more tasks; essay haystack from the pinned baber/paul_graham_essays parquet).
- Builder known-answer: the hard set at 64K rebuilt = E-0106 ru_*@64k items, 200/200 identical (messages and gold).
- Hard set (always in): ru_mk3, ru_vt, ru_cwe, ru_qa2 at 64K and 128K, 50 each (index 0-49).
- Screen candidates: ru_mk2 (niah_multikey_2), ru_mv (niah_multivalue), ru_mq (niah_multiquery), ru_fwe (fwe), ru_qa1 (qa_squad).
  Built with 60 instances at 64K; the A0 screen uses index 50-59 (10 per task), disjoint from the evaluated index 0-49.

## Task selection (from the 10-instance A0 screen at 64K)
- Add every candidate whose A0 screen accuracy is in [30, 90] %. If more than 3 qualify, keep the 3 closest to 60 %.
- If fewer than 2 qualify, fill up to 2 with the candidates closest to the band (distance to [30, 90]); ties -> the lower accuracy.
- The same added tasks are used at 128K (no 128K screen).

## Caps (from the feas118p7 ledger, protection OFF, one-shot prefill as p4)
- Smaller cap M_s: PK evicts prompt tokens in every row, max fraction ~13 % (as p4's boundary cells 16K@160 and 32K@256, both 13 %):
  64K -> 448 MB, 128K -> 832 MB (on the hard set: PK 200/200 rows, max 13 % at both).
- Larger cap M_l: the smallest grid cap at which no arm evicts any prompt token (all arms at 2-bit KV):
  64K -> 512 MB, 128K -> 1024 MB.
- Chosen to keep the KV at 2 bits at M_l (the most codec-sensitive point without eviction) instead of the 4-bit 768 / 1536 MB.

## Prefill / ledger
- One forward over the whole prompt (chunked prefill off), as p4, if the B200 smoke runs 128K prompts this way; then the first decode step
  compacts to N (classic SnapKV, obs = last 32 prompt queries). The ledger counts the streaming steady state (p4 rule); the transient bf16
  prompt KV during the one-shot prefill is harness memory (reported separately as the measured GPU peak above init).

## Analysis
- Accuracy = E-0106 RULER scorer (process_results; qa_1 / qa_2 process_results_part).
- Paired differences per item vs PK (same cap) and vs A0, SE over items (per task: sd/sqrt(50); overall: SE of the per-item mean over tasks).
- Token identity: rows whose generated ids equal PK's (same cap) and A0's.

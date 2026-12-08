# R18 — minimal PoC design for the #2 hypothesis (premise-supplied error; sealed, for review before any code)
Hypothesis (R16 Codex H2, ranked 2nd): some allocation differences persist after the needed evidence is put right before the answer. An access-only explanation (the compressed cache loses the evidence) predicts that supplying the evidence ERASES the s0le-knapsack ordering. A use-of-evidence explanation predicts the ordering survives.
Theory: decision theory. If a sufficient statistic is supplied, the residual error is decoding error given that statistic. Ordering that survives the supply cannot be due to access.
Items (verdict items, DIAGNOSIS ONLY): HELMET-200 at 16K, tasks with an identifiable gold evidence unit:
- kilt_nq / kilt_triviaqa / kilt_hotpotqa / kilt_popqa: the gold passage(s) (positive_ctxs);
- json_kv: the gold key-value line.
ICL is excluded: no single evidence unit.
Arms: FP16, s0le:3 / finals:7 (5.155), s0le:6 / finals:13 (5.762), unchanged.
Conditions per item:
- C0: the original prompt.
- C1: a copy of the gold evidence inserted immediately before the question; the original context stays (equal-length right truncation of the context so the total length is unchanged).
- C2 (control): an irrelevant passage of the same token length at the same position, drawn from the same item's hard negatives (RAG) or a non-queried key (json_kv).
Endpoints:
- Generated answer correctness (verdict metric).
- Teacher-forced complete gold-answer log-prob (two surface forms, as in helmet_logit_probe).
- Output length / type.
PREDICTIONS (committed):
- Access-only predicts knapsack - s0le (C1) ~ 0 while (C0) and (C2) keep the original sign.
- My prediction: at 5.762 the RAG ordering SURVIVES C1. The knapsack's RAG edge comes from use, not access, because KV / K swaps had no effect on json_kv and attention-W carried it. At 5.155, json_kv is already at ceiling (s0le top-1 0.995, gold lp -0.08), so the json_kv signal is uninformative there.
- Falsifier: the C1 difference CI includes 0 while the C0 difference excludes 0 at 5.762 RAG -> access-only.
Cost: 5 arms x 5 tasks x ~190 distinct prompts x 3 conditions, generation + teacher-forced gold. ~1.2 s per prompt-condition -> ~4.5 h single GPU; one job per arm on L40S, ~1 h each.
Questions for the reviewer:
(a) Is inserting a gold-passage COPY a fair 'supply', or does duplicating salient text change difficulty for all arms (it cancels in the difference only if additive)?
(b) Is right-truncating the context to keep length fixed a confound (it may drop the original gold passage)?
(c) Does this repeat any ledger row (context-response R; crossed-context M; Nov 7-8 correct-path copy confidence)?

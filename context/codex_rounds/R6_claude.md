# Round 6 — Claude (written before reading R6_codex.md)

## Red team on AUDIT1's "lower J loses 44-56 % in every family"
- The pair set counts every pair with unequal J and unequal family score, however small either gap. Most within-budget ln J gaps are below their own noise (SE 0.02-0.03), and most family-score gaps are below item noise. Two noise signs agree 50 % of the time, so 44-56 % is what we expect even if J were perfect above its noise floor.
- The registered 11-29 MAD test (22 equal-J, equal-memory pairs) found real calibration-family differences only at <= 5.155, and only along weights-vs-cache. Prediction committed now: restricted to pairs with |ln J gap| > 0.06 AND a family gap outside its item-bootstrap CI, lower J wins >= 70 % in Code / Re-rank / ICL and <= 55 % in RAG / SDQA.
- Falsifier: <= 55 % in every family under that restriction means J does not order configs even where both gaps are real.

## Proposal: exact-span margin product, from the logit pass (diagnosis first, metric only if it passes)
Observation: s0le at 4.548 ranks the gold first token of the json_kv UUID top-1 on 89 % of items, but gets 59 % exact. Teacher-forced total gold log-prob is -6.1, against ~0 for FP16, so the loss is spread over suffix tokens.
Theory: under greedy decoding, P(exact) = prod_t P(m_t > 0 | prefix correct). A metric that averages per-token divergence (J) weighs one wrong token of a 36-token span like a 1/36 share, while the task scores the product.
Hypothesis: across budgets and arms, json_kv exact accuracy is predicted by sum_t log Phi(m_t / s) of teacher-forced suffix margins (s fitted on FP16), not by mean gold log-prob.
Falsification: if the knapsack's 4.548 row (finals:1) has the SAME suffix-margin profile as s0le:0, the gap is not in copy margins (a decoding-path effect instead). Prediction: the knapsack's min suffix margin is higher on >= 60 % of the 50 items only it gets right.
Minimal PoC: zero extra GPU; the per-token lp_tok is already in save/logit/Qwen3-8B_a.jsonl (needs per-token margins too; cheap rerun of 2 rows if lp alone is not enough).
Self-critique: a "copy" or "key-token" search metric was closed before (needle / recall / key-token failed as objectives). This is a diagnosis of the mechanism; if it holds, the open question is what benchmark-agnostic calibration text contains such spans. I have no answer that is not a closed idea.

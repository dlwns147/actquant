# Follow-up from the user (G-80, verbatim)
"단기적으로는 state 및 KV mixed precision 이 각각에서 기존 최신 최선 연구보다 좋은 모델링을 얻는 거임"
= Short term, the goal is a mixed-precision cost model for the recurrent state and, separately, one for attention KV, each better
than the latest best published modeling on its own axis. The joint KV x state split comes after.

Revise your proposal under the same design_proposal rules (PROMPT.md in this folder): give one candidate per axis (state; KV),
each against the strongest published modeling on that axis (search through 2026-12-18), with its model equation, the
assumptions, the prediction that differs from that rival, and the cheapest decisive test on Qwen3.5-4B W4. Keep any joint
candidate only as a later step. Same output format as your first answer.

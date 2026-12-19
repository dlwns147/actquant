```plan
goal: "G-80"
question: "Does quantization error in the recurrent state (and separately in the K3 KV cache) cause long generations not to end, through which mechanism, and how much of the cap gap does each explain, before non-termination is used as a score or a price?"
theory: "Interventions on the state codec alone move caps on identical items and seeds: DB7 46.5 %, HX1017 31.7 %, DB7+quad 28.7 %, G7 72.2 % MATH (E-0169 p5, E-0170 fin); finished-item accuracy stays ~97 %. KV was fixed at K3 in all of them: its share is unmeasured. Mechanism open: E-0153 p5 attributes 48 % [32,62] of the cap gap to traces that stated the right conclusion (boxed 7 % [4,11]); state head norms reach thousands of times fp32 in unfinished traces (observations 12-17). Correlation only."
method: "none"
method_step: "S1"
baseline: "HX1017 66.24 / 78.21, DB7 52.15 / 68.41 MATH / ZebraLogic (experiments/E-0169/results/probes/p5.md); A0 = bf16 KV + fp32 state reference (CHARTER)"
measures: "cap share and accuracy under restore arms on the same items and seeds; the verdict stays MATH + ZebraLogic accuracy at 16,384 tokens; confirmed: user G-106 '답이 안끝나는 걸로 스코어를 구해도 되긴하는데'"
prediction: "state restore removes most of the DB7-vs-A0 cap gap and KV restore little (theory: the state is re-quantized every token in a feedback loop, KV once per token) vs rival: KV error explains a comparable share, or caps come from task difficulty that any perturbation exposes"
steps:
- {id: S1, kind: "idea", does: "idea cycle that starts after S2's first restore results are in its evidence: remedies must name the causal stage they act on (state vs KV, reaching a conclusion vs stopping after it) and forecast the restore-arm pattern; DB7, HX1017, quad and G7 are arms", advances: "design", ceiling: "at most +31.7 pp MATH over HX1017 (cap share x finished accuracy), experiments/E-0169/results/p5/cap_table.md", goal_line: "theory-grounded methods that allocate the runtime memory -> a method aimed at the measured cause", branches: ["a remedy beats HX1017 -> S3", "no remedy -> replan", "not measured (engine or budget): repair -> S1"]}
- {id: S2, kind: "probe", does: "first, beside S1: on capped and finished DB7 traces (E-0169 rows, non-verdict reuse), restore arms from the same prefix: fp32 state at token T (T = first divergence from A0, 2K, 4K, 8K), bf16 KV at T, both, neither; plus A0 vs K3-only (fp32 state, K3 KV) and state-only (bf16 KV, DB7 state) full runs on a 200-item MATH subset; record stop rate, repetition onset, state norm trajectory", advances: "test", ceiling: "measured here: the restore arms", goal_line: "joint KV + recurrent-state optimization -> the KV vs state share of the cap gap, which axis to price", branches: ["state restore ends most caps, KV little -> S3", "KV share comparable -> replan", "neither restore ends caps -> replan", "not measured (restore path fails its oracle check or GPU cap): repair the restore path or use the 64-item slice -> S2"]}
- {id: S3, kind: "derivation", does: "first-passage decomposition of accuracy into P(reach a correct conclusion) x P(stop | conclusion) x P(correct | finished) per arm, fitted to nothing, checked on the S2 restore arms", advances: "theory", ceiling: "at most +31.7 pp MATH over HX1017 (cap share x finished accuracy), experiments/E-0169/results/p5/cap_table.md", goal_line: "theory-grounded methods -> which stage a state price must predict", branches: ["identified -> S1", "not identifiable -> replan"]}
caps: {scouts: 0, derivations: 1}
running: "E-0173 / E-0175 (codec arms) and E-0174 p2 (A1 fork timing) continue; E-0171 / E-0172 continue"
failed_before: ["width-cost cycles without a winner: process/ideas/1220-0646-G_80-S1/select.md", "E-0174 p1 cost projection over cap"]
against: ["observational 48 % vs 7 % attribution depends on the conclusion detector (E-0153 p5)"]
alternative: "keep pricing by exit rate (HX1017 selector); not now: the user asks for the cause first"
answer: "to question.md"
```

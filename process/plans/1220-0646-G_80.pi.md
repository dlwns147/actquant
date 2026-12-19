```plan
goal: "G-80"
question: "Can a benchmark-free cost that prices a plan's and a codec's risk of never ending its reasoning (cap hits) select state widths and codec that beat DB7 and GGA+PW at equal bytes on MATH and ZebraLogic?"
theory: "With caps scored zero, accuracy = P(finish) x P(correct | finish) (E-0168-p4 reading). In E-0168/E-0169/E-0170 finished-item accuracy is ~97 % for every non-G7 MATH arm; all gaps are cap share. Two cap-cutting changes exist: plan HX1017 (picked by free-generation exit rate on the original prompt, -14.8 pp caps) and subtractive quad dither (-17.7 pp caps). Missing: why they cut caps, a price that predicts it, and whether quad's ZebraLogic finished-accuracy drop (97.5 -> 85.7) is a second effect."
method: "none"
method_step: "S1"
baseline: "DB7 52.15 / 68.41 and G7 (GGA+PW) 26.99 / 19.78 on the fresh E-0169 set, experiments/E-0169/results/probes/p5.md"
measures: "MATH + ZebraLogic accuracy, 16,384-token cap, two seeds, caps = 0, length bins; long input deferred (user G-99: '긴입력 태스크는 잠시 미루고 긴출력에 집중'); practice: GGA, PM-KVQ, KIVI report task accuracy on generation benchmarks"
prediction: "none: no model yet predicts which plan or codec cuts caps; exit-rate selection and dither are empirical"
steps:
- {id: S1, kind: "idea", does: "idea cycle on the deficit 'termination failure under state error' (another deficit than the two cycles on Eq. 8 ordering): authors use E-0169 p5, E-0170 fin and the cap-zero identity; remedies must give a benchmark-free price of cap risk and a frozen forecast of plan and codec ordering; DB7, G7 and the quad x HX1017 cells are arms", advances: "design", goal_line: "find novel, theory-grounded methods that allocate the runtime memory -> a method of ours for the state", branches: ["remedy beats DB7 + quad and its control -> S4", "no remedy -> replan", "not measured (selector or engine fails smoke): repair -> S1"]}
- {id: S2, kind: "probe", does: "beside S1: 2x2 confirmation on an unread manifest: plan {DB7, HX1017} x codec {rtn, quad}, MATH + ZebraLogic, frozen forecast: additive caps cut", advances: "test", ceiling: "at most +45 pp MATH (DB7 cap share 46.5 % x finished accuracy 97.4 %), experiments/E-0169/results/p5/cap_table.md", goal_line: "better long-generation benchmark results than the strongest published KV / state methods at equal measured runtime memory -> whether the +14 / +16 pp gains hold and add", branches: ["both hold -> S1 arms", "one fails -> drop it from S1", "not measured (engine) -> S2 repair"]}
- {id: S3, kind: "note", does: "zero-generation rescue/damage split on stored rows (E-0169 selector rows, E-0170 rows): which items quad and HX1017 rescue or break, by length bin and Zebra grid", advances: "theory", ceiling: "at most +45 pp MATH (cap share x finished accuracy), experiments/E-0169/results/p5/cap_table.md", goal_line: "S1 -> gives the authors the mechanism", branches: ["split found -> S1 packet", "no split -> S1 without it"]}
- {id: S4, kind: "prereg", does: "locked contest of the S1 winner vs DB7, G7, quad, HX1017 on fresh items", advances: "test", ceiling: "trial: the S1 winner", goal_line: "Success = better long-generation benchmark results -> the verdict", branches: ["win -> replan (method in use)", "loss -> replan"]}
caps: {scouts: 0, derivations: 1}
running: "none"
failed_before: ["two idea cycles on Eq. 8 ordering without a winner: process/readings/E-0168-p4, E-0169-p5"]
against: ["HX1017 came from a control, one selector draw: process/readings/E-0169-p5/reading.md", "quad hurts finished ZebraLogic answers: process/readings/E-0170-fin/reading.md"]
alternative: "adopt quad + HX1017 now and move to KV; not now: neither is a method of ours or confirmed"
answer: "none"
```

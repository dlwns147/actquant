```plan
goal: "G-80"
question: "Which published state cost model is strongest in our setting, and does pricing only the state error that survives the per-head readout norm after later writes choose a better equal-byte plan than it?"
theory: "Missing: which part of a stored error matters. Import from fixed-point filter theory plus scale invariance: an error parallel to the state is removed by the RMS norm at once and returns only as a change of direction when later writes are added. Eq. 8 and C_w price raw or first-order energy."
method: "none"
baseline: "GGA 2K Eq. 8 + DP, 46.67 % at 7 MB, experiments/E-0138/report.md; GGA+PW rule, experiments/E-0128/results/probes/p50.md; PACE ranking and Gramian at 7 MB with our codec: not run, S1 runs them"
measures: "Paired MATH development accuracy at the 16,384 cap at equal state bytes, cap rate and length bins; accuracy is the verdict only, confirmed: G-89"
prediction: "none: the S2 derivation must give a signed one before S3"
steps:
- {id: S1, kind: "probe", does: "Build same-codec 7 MB head plans from the published PACE retained-error rule and the Gramian rule (gates and one-write rounding energy on non-benchmark text) and run them against Eq. 8 DP on fresh MATH development items with the final score; plan overlap reported first, plans equal on >= 95 % of heads not run", advances: "test", branches: ["a published rule beats Eq. 8 DP beyond 2 SE -> S2", "Eq. 8 DP stays best or tied -> S2"], cost: "<= 8 GPU-h, 1 executor call"}
- {id: S2, kind: "derivation", does: "Price of the state error after the readout norm: exact conversion of the parallel part by later writes into direction error, with the pure-rescaling null, the limit in which it returns to C_w or Eq. 8, and the sign it gives to Eq. 8 2K against 16K", advances: "design", branches: ["a distinct per-head price, measurable on the four captured traces, with a signed forecast -> S3", "reduces to C_w, Eq. 8 or the PACE rule -> replan"], cost: "1 author + 1 review call"}
- {id: S3, kind: "first_test", does: "Traces first (<= 8 GPU-h): the plan must differ from the S1 winner, Eq. 8 and C_w on >= 5 % of state bytes; then the accuracy contest at 7 and 9.1 MB against the S1 winner and Eq. 8 DP on fresh items", advances: "test", branches: ["wins beyond 2 SE against both -> replan", "ties or loses or no distinct plan -> replan"], cost: "<= 30 GPU-h"}
caps: {scouts: 0, derivations: 1}
running: "none"
failed_before: ["prices on forced tokens: C_w 0.681 and replay 0.715 missed their forecasts, process/readings/E-0155-p2/reading.md", "token-branch price: known, no per-head table, process/derivations/tbr1/review_1.md"]
against: ["S2 may reduce to C_w, which did not order plans better, scouts/261219-0301-qphJ/gate_claude.md", "S1 alone adds no contribution of ours"]
alternative: "Choose whole plans by a replay score instead of a per-head price: replay missed its forecast and the 0.715 is undecided"
answer: "none"
```

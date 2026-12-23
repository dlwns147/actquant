# E-0191

Question: From an identical prefix, does recurrent-state quantization error change long reasoning by shifting the probability of closing the thinking (h) or by changing what is written instead (r), and is the effect signed (reverses with the error's sign)?
Goal sentence: G-80: best state mixed precision with an own, benchmark-free cost model

## Scored results
{"t": "2026-12-23 14:32", "run": "r17", "result": "exact reader's closing rate on W5S free text 0.27 [0.08, 0.73] of that on HX1017 text (text drift, frozen rule met); DB7 1.11 [0.38, 3.02] (not shown); unfinished texts of all 5 plans: 0.006-0.039 expected closes per 16k text under exact state (exploratory); 80 maths texts per plan"}
{"t": "2026-12-23 15:16", "run": "r37", "result": "step 4c(b) held-out plans: leftover push P - A of the cue log-odds W5S +0.19 [0.08, 0.32], HG7 +0.38 [0.30, 0.48] (forecast +0.33, window 0.17-0.50), closing -0.42 [-0.62, -0.23], -0.60 [-0.86, -0.35] (window -1.1 to -0.35); 16 forced texts"}
{"t": "2026-12-23 16:46", "run": "r48", "result": "exact state + HX1017's per-head write gain closes 53.5 % against 40.8 % with DB7's gain: +12.75 [9.25, 16.5] of the deployed plan gap 13.5 [9.0, 18.0]; exact 47.0; 200 non-benchmark prompts x 2 seeds, cap 16,384 (trim half of the frozen test invalid: state blew up)"}

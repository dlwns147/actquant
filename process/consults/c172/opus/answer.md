1. **No.** Fact 2's ceiling only holds if a cut leaves the text's length unchanged, and fact 3 shows that it doesn't. Moving a single choice (162 slow-decay heads to 2 bit early) raised maths at 8K .50 from 40 to 91 and at .60 from 40 to 90. The maths misses are mostly texts that never end, and at .60 none of those was stopped by memory. They ran out of tokens. So the room is about 50 maths points at every cap, not 10. The fact 4 prices fail for the same reason: they measure KL on a fixed, given text, so they cannot see that a cut changes how many tokens the text will need. The measurement that shows the room is the curve of "closed by token t" for each plan, at the same prefixes (31 % against 2 % at token 5,120 with identical KV). One worry: XW maths at 16K (88) beats the original, which leaves 55 % of maths texts unended. Part of the gain is the model thinking too long, not memory.

2. **Root problem.** A state cut has two effects that X folds into one number. One is damage to the content of tokens. The other is a change in how likely the text is to close at each token. Under one growing budget the second effect costs bytes, because every extra token adds KV. X's price is the squared effect on log-probabilities of a fixed 2,048-token replay. It has no sign, and it cannot see the end-of-thinking token as a decision.
   - **Hypothesis.** Coarse slow-decay heads, rounded again at every token, blur the long-range record of "already checked this". The model then re-verifies less, its chance of closing rises, and the text gets shorter.
   - **Why puzzles break.** The same heads carry exact structure (grid cells, separators). Blurring them produces wrong grids and missing commas, which is the puzzle failure.
   - **Confirm.** At matched prefixes, XW should raise p(`</think>`) and lower p("wait"/"alternatively"). The q'S reads of the slow heads should differ most at positions that re-check earlier steps. The extra puzzle error should sit on tokens copied in the answer, not spread evenly.
   - **Refute.** The hypothesis fails if the length change appears with no change in the end-token logits, or if the puzzle error is not concentrated in copied tokens.

3. **Method: price each cut by whether the text survives the budget.**
   - **Observes:** the remaining bytes B; the bytes each new token costs at current widths, r, so T_left = B/r; and the model's own end hazard h_t = p(`</think>` | prefix).
   - **For each unit u**, from the same replay gradients X already uses:
     - D_u = squared first-order damage on non-end tokens (X's term, restricted).
     - E_u = the signed first-order change in the summed end-token log-hazard H = Σ_{t≤T_left} h_t.
   - **Objective:** log-likelihood of the content plus log P(close by T_left), with log P ≈ log(1 − e^{−H}).
   - **Decision:** lower the u with the smallest (D_u − w·E_u) / bytes_u, where w = ∂ log P/∂H = e^{−H}/(1 − e^{−H}).
   - **Why it is not a hand rule or a forgetting knob:** w is not tuned. It comes from the survival bound and the budget, and it uses no labels.
     - When memory is loose, H is large, w goes to 0, and the method reduces to X. That keeps the puzzles at .60 and above.
     - When a text is heading past T_left, w is large and cuts that bring closure forward are preferred. This happens per text and over time, not as XW's fixed list of 162 heads.
     - E_u is signed, so a cut that delays closure is penalised. A KV cut can also win on this term.
     - Puzzles mostly close within budget, so w stays small for them and D_u still protects the heads that carry structure.
   - Fixing the layer-0 scale (fact 5) is published and goes underneath this; it is not ours.

4. **Test (about 3 GPU-hours).**
   - **Step 1 (about 1.2 GPU-h):** on 40 maths and 40 puzzle prefixes at token 2K, check whether each head's E_u predicts the measured change in closure within 3K tokens under single-head cuts. **Kill** if the Spearman correlation is below 0.3.
   - **Step 2 (about 1.8 GPU-h):** 400 free continuations at 8K .50. **Kill** if the total is at or below XW's 79.5, or if puzzles fall below 74 (X).
   - **Forecast:**

     | 8K cap | Maths | Puzzles | Total |
     |---|---|---|---|
     | .50 | 85 | 78 | about 81 |
     | .60 | 88 | 86 | about 87 (XW 80, X 67) |

5. **Can there be a contribution here?** A contribution exists, but only if it is framed as the coupling between length and budget. XW also helps at .60, where memory never binds, so part of the effect is generic. Quantised slow heads curb overthinking, close to 2611.40077 and against 2611.12127. Our own part is the end-hazard term priced by T_left. If step 1 fails, the smallest change that opens a contribution is to allow raising widths back up (bits only, no new knob). Then a cut used to bring closure forward can be undone for the answer phase, so maths keeps its gain and puzzles get their copy precision back.

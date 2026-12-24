### 1. What is being forgotten?

My bet is that forgetting clears stale reasoning on maths but erases the **task instructions and output schema** on puzzles. The model loses track of how to deliver its answer, sometimes before it loses the answer itself.

In `step26b`, 25 correct solutions have broken formatting versus five before, and 21 generations stop inside thinking versus one. Yet finished wrong answers rise only 0.7 points. The rival is loss of intermediate deductions. The 8.8-point lenient loss leaves room for that, although missing answers and truncation alone can produce it. A simple tendency to stop earlier cannot explain the extra 19 truncations.

HX1017 appears to exploit useful forgetting incidentally through quantization. The matched controls and unseen twins support causality on maths. But its 22 heads have shorter median memory than controls (86 versus 180), and only one overlaps the 77. Step 28 must establish whether this distinction matters on puzzles.

### 2. Cheapest discriminating test

Teacher-force existing successful RSR puzzle traces through RSR and HF at identical widths. On identical prefixes measure changes in log probability of:

- `</think>`, JSON keys, delimiters and legal termination.
- Solution values and earlier deductions that reuse distant clues.
- Premature EOS inside thinking.

Separate by distance from the prompt. Repeat HF replay with the original schema restated immediately before the answer, using an equal-length irrelevant insertion as control.

Selective recovery of structural tokens with intact values supports instruction loss. Persistent damage to deductions and values despite schema recovery refutes it as the main cause. Uniform EOS shifts without content-specific damage favor a stopping-control explanation.

### 3. Price retention explicitly

On independent synthetic long arithmetic and random key–value retrieval prompts requiring prescribed JSON, collect baseline traces without grading. For each head individually impose 5% decay at fixed DB7 widths. Score

\[
S_h=\Delta\log p(\text{close})-
\operatorname{mean}_{t\in R}D_{\rm KL}(p_0^t\Vert p_h^t).
\]

Average the first term at baseline arithmetic thinking closures. Let \(R\) contain delayed retrieval values, schema keys, delimiters and thinking closures on retrieval traces. Average within text first.

Freeze the highest 22 positive scores. Generate once against DBR on the paired 634 items with original seeds and cap. Require MATH’s gain CI above zero and ZebraLogic’s lower bound above −2 points. Abandon this score if puzzle harm persists or maths gain disappears. `sel194` already warns that benefit alone favors S77.

### 4. Prior work

[Gated DeltaNet-2](https://arxiv.org/abs/2605.22791) separates erase and write gates. [Mamba](https://arxiv.org/abs/2312.00752) discusses boundary resets. [StreamingLLM](https://arxiv.org/abs/2309.17453) preserves initial attention tokens, an architectural analogy. I have not verified an exact recurrent prompt-anchoring precedent.
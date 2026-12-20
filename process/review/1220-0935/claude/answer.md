I'm a reviewer for items 1, 6 and 3, looking at plan 1220-0838-G_80 just before it runs. The review's rules say I don't run project code and don't write to the project. Every claim below cites a file.

## 1. Research

**The question now.** The user's short-term goal (G-80/G-81) is a model of what state mixed precision costs, one that beats the published state methods (GGA+PW, PACE, STEP). G-106 asks first whether state or KV error is what makes answers not finish.

**Where the chain stands.** The step from method to a decisive test has been stuck since E-0169 p5:
- Every forecast width-cost model has failed. A1's forecast +1.1/+0.6 pp came out −14.09/−9.80 pp, and Eq. 8 got 63 % of MATH pair orderings wrong (`process/readings/E-0169-p5/reading.md:5,10`).
- The two real gains on file are not a cost model:
  - HX1017, picked by the empty-history selector: +14.09/+9.80 pp.
  - Quad dither on DB7: +16.29 pp MATH (`experiments/E-0170/results/probes/fin.md:26`).

**Is the work in progress any good?**
- **S2 (E-0176, the 2x2 restore of state and KV precision).** It is cheap (about 5 GPU-h, `experiments/E-0176/report.md:9`) and the right first causal step. But its state-at-K3 contrast is already settled by randomized interventions on file. Changing only the widths at fixed K3 moves the cap share from 72.2 % (G7) to 31.7 % (HX1017). Changing only the codec moves it 46.5 → 28.7 % (`experiments/E-0169/results/p5/cap_table.md:3,8`; fin.md:15-16). So a trivial forecast ("state restoration cuts caps") passes S2's go line, and the branch "no resolved excess → suspend exit pricing" is practically unreachable.
  - The new information is in the KV-only cell and the interaction. At 360 MATH and 183 Zebra items × 2 seeds, my estimate is a paired SE of about 2 and 3 pp. Under sup-t bands the smallest effect it can reliably detect is roughly 7 and 10 pp. A KV effect of a few points will read "unresolved", not "absent".
- **S4 / A1 (pricing each head by its exit hazard) cannot meet its own gate at decode cadence.** The cadence fix (DEC-1220-k) made replay go one token at a time (`experiments/E-0174/code/fork174.py:1-4`).
  - Tokens needed: 768 moves × 256 rollouts × 8,047 tokens × ½ layer sharing × 2 iterations ≈ 1.58 G forced decode tokens.
  - At the best engine throughput on file, 3,648 tok/s (`process/readings/E-0170-fin/reading.md:8`), that is about 120 GPU-h. Even at the 6,000 tok/s deployment bar it is about 73 GPU-h. The gate is 18 GPU-h.
  - E-0174 p4 (job 1845782) is spending a queue slot to confirm arithmetic.
- **A result nobody follows up.** On MATH, accuracy among finished answers is 96–97 % in every arm (fin.md:15-17), so MATH accuracy ≈ 1 − cap rate. Also, 48.2 % of the cap gap is in capped traces that already contain the gold answer (`process/readings/E-0153-p5/reading.md:3`). So most of the width and codec gains may be about *stopping*, not reasoning fidelity, and no verdict reports this split. E-0176's frozen analysis has open- versus post-thinking caps and repetition, but no "gold answer present before the cap" (report.md:8).

**What I would do next:**
1. Before E-0176 scores, add a gold-before-cap readout to `analyze176.py` and store the full text.
2. Close A1 on the arithmetic above.
3. Let the E-0176 KV and interaction cells decide whether the next pricing idea is state-only.
4. Look for a price computable in one pass per plan, not one full replay per head move.

**New idea: state noise acting like sampling temperature.** Accumulated state error adds noise to the logits, which acts like a higher sampling temperature. That flattens the choice between stopping and "wait", so more runs hit the cap.
- *Why the numbers make it plausible:*
  - Caps follow the accumulated state error: quad cuts it by 22–30 % at writes 255/511 and caps fall (E-0170 reading:7).
  - Finished answers stay about 97 % correct, which fits a flatter exit decision rather than corrupted reasoning.
  - A scout listed "internal noise as temperature" as open (`scouts/261219-0301-qphJ/claude_1.md:33`). No plan or experiment has tested it.
- *What it would buy:* if true, a plan's price would be the logit variance it adds on its own rollouts. That is benchmark-free and costs one pass per plan.
- *Smallest test:* run DB7/K3 at about 25 % lower sampling temperature on the E-0176 MATH panel, one seed.
- *What would show it wrong:* the cap reduction is under one third of the DB7−A0 cap gap, or caps go up (low temperature is known to cause loops).
- *Cost:* about 0.5 GPU-h.

## 6. Validity and the user

- **Scored termination.** If the gains are mostly stopping, any cost model fitted toward them optimizes exit behaviour. G-106 allows scoring by non-termination, but only after the cause is shown. The gold-before-cap split is what tells the two apart.
- **Reused manifests.** HX1017 became the benchmark after its verdict on the same E-0169 manifests that E-0173/E-0175 reuse. Paired arms share the item noise, but the HX1017 headroom figures (33.76/21.79 pp) carry winner's-curse bias.
- **No comparison to the original model yet.** Nothing on file compares against the unquantized state and KV. E-0176's a4 arm supplies this for the first time, and it is worth reporting as such to the user.
- **G-106 itself** ("인과가 반대인거 같은데", the causality seems reversed) is answered in substance by the S2+S3 design: restoring from the prompt versus restoring on identical histories. Nothing was misread.

## 3. Models and roles

- **Plans.** The PI and Codex plans are nearly identical: a factorial restore from the prompt, checkpoint swaps, A1 gated on restore evidence, and the rounding trial alongside (`process/plans/1220-0838-G_80/codex.md:11-13` versus plan.md). The referee itself calls the disagreement "sequencing" (referee.md:3). Both drew on the same readings and on the last review, so this is agreement by shared input, not two independent views. Neither did the gate arithmetic above.
- **Readings (Codex).** Strong. They derived A = 1 − c − w, the 81 % ZebraLogic offset and the bias quad's clipping adds at the range edges.
- **Executors (Claude).** Correct and candid. E-0174 p1 stopped on its own projection and asked; E-0173 p2 found that the test was wrong, not the codec.
- **Last review.** Changed what was done: F4/F6 cancelled E-0174 p3 (decisions.jsonl:243). But the fix it led to made A1 about 128× more replay-bound (64 → 8,192 rounds), and nobody re-ran the cost gate.
- **Gemini** sat out (quota).

```review
findings:
  - {claim: "E-0174 A1 cannot pass its 18 GPU-h gate at decode cadence; p4 qualification only confirms arithmetic", evidence: "fork174.py:1-4 token-by-token replay; p1.md:7 768 moves, 256 rollouts, 8,047 tok; 768*256*8047*0.5*2 = 1.58G tokens / 3,648 tok/s (E-0170-fin reading:8) = 120 GPU-h, 73 GPU-h even at 6,000 tok/s, vs gate 18", consequence: "S4, the plan's only new width-pricing method, is unreachable; Slurm slots and executor calls go to a foregone stop", fix: "apply E-0174's Stop-if now on this projection unless p4 measures >= 24k forced tok/s; move the pricing idea to a one-pass-per-plan quantity", now: false}
  - {claim: "MATH verdicts measure stopping more than reasoning, and no analysis separates gold-found-but-not-stopped caps", evidence: "E-0170 fin.md:15-17 finished accuracy 96-97 % in all arms so accuracy ~ 1 - cap; E-0153-p5 reading:3 48.2 % of cap gap has gold answer present; E-0176 report.md:8 analysis lacks this split", consequence: "width/codec gains and any cap-based price may optimise exit behaviour, which G-106 says must be shown causally first", fix: "before E-0176 scoring, add gold-boxed-before-cap per arm and transition to analyze176.py and store full text; re-lock", now: false}
  - {claim: "S2's state-at-K3 branch is already decided by randomized interventions on file; its new information (KV-only, interaction) is underpowered", evidence: "cap_table.md:3,8 widths alone 72.2 -> 31.7 % caps at fixed K3; fin.md:15-16 codec alone 46.5 -> 28.7 %; E-0176 360 MATH/183 Zebra x2 seeds, paired SE ~2/3 pp, sup-t MDE ~7/10 pp", consequence: "a trivial forecast passes the go line and S3/S4 follow automatically; a few-pp KV effect reads as absent", fix: "freeze before scoring that the decision rests on the KV-only and interaction cells, with their MDE, and that unresolved KV is not 'no KV effect'", now: false}
idea: {text: "State quantization noise acts like a higher sampling temperature at the exit decision; price a plan by the logit variance it injects on its own rollouts", test: "DB7/K3 at ~25 % lower sampling temperature on the E-0176 MATH panel, one seed; reject if the cap reduction is < 1/3 of the DB7-A0 cap gap or caps rise", cost: "~0.5 GPU-h"}
```

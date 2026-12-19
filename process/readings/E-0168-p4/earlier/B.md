## B1
- name: Complete-plan interference search
- cause: Additive write costs omit downstream interaction; replay corrects 11/12 large live-score errors.
- objective: Minimize mean teacher-to-plan JS on forced prefixes under 6,998,368 B.
- changed_choice: Replay complete allocations and paired width exchanges jointly.
- incumbent_choice: Minimize additive Eq. 8 costs with GGA pivots.
- example: HX0 5.2413 versus HX1017 5.3846; replay favors HX1017 by 0.000683.
- predicted: MATH 51 ± 8%, Zebra 27 ± 11%, ordering error 15 ± 7%, E-0153/E-0155 extrapolation.
- rival_predicts: DB7 46 ± 7%, G7 23 ± 7% MATH.
- falsifier: No ordering improvement and simultaneous upper bound below +4 pp versus DB7.
- control: DB7 with the same feasible width menu.
- nearest_method: EvoPress uses output KL for compression search; this evaluates recurrent codec interactions.
- cost: Two engineering days, 8 GPU-h estimated, zero extra runtime bytes or operations.

## B2
- name: Completion-probability matching
- cause: Missed reasoning exits contribute to excess caps; E-0153 p5 broad conclusion share 48.2%.
- objective: Minimize prompt-mean squared teacher-candidate noncompletion probability difference.
- changed_choice: Estimate paired completion risk with independent seed halves and select on fresh prompts.
- incumbent_choice: Price individual writes independently of eventual completion.
- example: HX0 versus HX1017 pooled squared risks 0.0408 versus 0.0019 at teacher cap 0.45; conditional comparison unmeasured.
- predicted: MATH 55 ± 9%, Zebra 31 ± 13%, ordering error 12 ± 8%, E-0153 extrapolation.
- rival_predicts: Whole-plan replay 51 ± 8%, G7 23 ± 7% MATH.
- falsifier: Reduced calibration risk fails to reduce held-out excess caps and accuracy ordering errors.
- control: Whole-plan forced-token replay without completion scoring.
- nearest_method: RTAQ protects designated termination experts; this matches free-running completion probabilities.
- cost: One engineering day, 12 GPU-h estimated, zero extra runtime bytes or operations.

```launch
ok_to_launch: false
code_sha256: 62a241b0a44702d6089eb8e79801cc1aac9bb6ae290a28b838c91c0ce389c35d
issues:
- {where: "code/scorer.py:score_ids", registered: "Compare the final number after </think> with gold when EOS arrives before the cap.", computed: "extract_answer gives a boxed answer priority over a later number. For gold 18, a completion ending in '</think> I get \\boxed{17}. Correction: the final answer is 18.' followed by timely EOS scores as wrong.", flip: "On 300 paired 4B items with an EF8 minus RTN8 gain of 90 correct answers, one such Weyl8 answer changes its measured gain from 72 to 71. R falls from 0.800 to 0.789, changing WIN to HOLD if the other gates pass.", fix: "Parse the last numeric answer in the post-thinking text even when an earlier number is boxed. Test the correction example in both directions and rescore the saved dev completions before applying the launch gate."}
```
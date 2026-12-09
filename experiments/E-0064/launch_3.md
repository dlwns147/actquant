```launch
ok_to_launch: false
code_sha256: e572ac0eb1734a741ebef4525a46dd283d66e4c8efb3f691c360c87a1065a143
issues:
- {where: "code/scorer.py:last_number", registered: "With EOS before the cap, compare the final number after </think> with gold.", computed: "For gold 18, a completion ending in '</think> My answer is .18' followed by timely EOS earns credit. The regex starts at the first digit and extracts 18 from .18.", flip: "On 300 paired 4B items with EF8 minus RTN8 equal to 90 correct answers, one false Weyl8 credit raises its gain from 71 to 72. R rises from 0.789 to 0.800, changing HOLD to WIN when the interval and cap gates pass.", fix: "Parse leading-point decimals as whole signed numbers and normalize .18 to 0.18. Add a regression case with gold 18, then rescore the saved smoke and dev completions before launch."}
```
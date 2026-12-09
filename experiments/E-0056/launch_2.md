```launch
ok_to_launch: false
code_sha256: 645454149c11a6bf853186426bbd306d86a3380ac1704200274cec12a4042c35
issues:
- {where: "scripts/score.py:value", registered: "The point-score win row requires qkS minus kcG recovery to exceed 0.15. Equality leaves the row unmet.", computed: "With 165 qkS and 120 kcG recoveries on 300 paired events, the exact difference is 45/300 = 0.15. Subtracting the separately rounded arm means gives 0.55 − 0.40 = 0.15000000000000002, so the row passes.", flip: "If the other win rows pass and neither kill row passes, the point verdict changes from hold to promote. The verdict of record handles this boundary correctly.", fix: "For paired binary recovery rows, sum the within-event differences and divide once by the number of pairs, as stats56.paired does."}
```
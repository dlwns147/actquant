"""Table-driven regression test of scorer.last_number / equals_gold: (text after </think>, gold, expected credit).
Includes every number case of launch_1 / launch_2 / launch_3 (marked L1/L2/L3) and the exec_3 dev-set cases."""
import scorer as S
C = [
 # launch_2 (boxed priority) / launch_3 (leading point)
 ("\\boxed{17}. Correction: the final answer is 18.", "18", True),      # L2
 ("\\boxed{18} which is half of 36", "18", False),                      # L2 reverse (last number wins)
 ("My answer is .18", "18", False),                                     # L3
 ("My answer is .18", "0.18", True),                                    # L3 normalised
 ("My answer is 0.18", "18", False),
 # launch_1 style: commas / trailing point / plain
 ("total 1,018", "18", False), ("total 1,018", "1018", True), ("total 1,018.", "1,018", True),
 ("5 apples, so 18", "18", True), ("so 18.", "18", True), ("so 18.\n", "18", True), ("so 18...", "18", True),
 ("so 18.50", "18.5", True), ("so 18.0", "18", True), ("so 18.00001", "18", False), ("so 18.0000001", "18", False),
 # signs
 ("it is -18", "-18", True), ("it is -18", "18", False), ("it is +18", "18", True), ("it is \u221218", "-18", True),
 ("5-3", "3", True), ("x=-0.5", "-0.5", True), ("range 2-18", "18", True),
 # currency, percent, units
 ("\\boxed{80\\%}", "80", True), ("80%", "80", True), ("\\$25.00", "25", True), ("$25.00", "25", True),
 ("$1,250.50", "1250.5", True), ("18 km", "18", True), ("18km/h", "18", True), ("\\boxed{18\\text{ apples}}", "18", True),
 ("\\boxed{\\$18}", "18", True),
 # fractions
 ("\\frac{1}{2}", "0.5", True), ("\\dfrac{3}{4}", "0.75", True), ("\\tfrac{3}{4}", "0.75", True),
 ("-\\frac{1}{2}", "-0.5", True), ("3/4", "0.75", True), ("so 36/2", "18", True), ("\\frac{1,000}{4}", "250", True),
 ("\\frac{1}{0}", "1", False), ("\\boxed{\\frac{36}{2}}", "18", True),
 # scientific
 ("1.8e1", "18", True), ("1.8 \\times 10^{1}", "18", True), ("1.8 \\times 10^1", "18", True), ("2e3", "2000", True),
 ("1.5\u00d710^3", "1500", True),
 # no number / gold forms
 ("none at all", "18", False), ("", "18", False), ("answer 18", "18.", True), ("answer 18", "1,8", False),
 ("the answer is 007", "7", True), ("answer 18 and then 19", "18", False),
 ("\\boxed{18}\n\nThus 18 eggs", "18", True),
 # exec_5 (launch_4): sign across currency, undefined / unparsable final token, exact equality, no float
 ("-$18", "-18", True), ("-$18", "18", False), ("-\\$18", "-18", True), ("-\\$18", "18", False), ("$-18", "-18", True),
 ("-$ 18", "-18", True), ("+$18", "18", True), ("\\boxed{-\\$18}", "-18", True), ("cost 5-$3", "3", True),
 ("Estimate 18. Final answer: 1/0", "18", False), ("18 then \\frac{1}{0}", "18", False), ("1/0 then 18", "18", True),
 ("so 18 or 1e999999999", "18", False),
 ("1e400", "18", False), ("18", "1e400", False), ("1e400", "1e400", True), ("18.0000000000000001", "18", False),
 ("0.30000000000000004", "0.3", False), ("so 0.3", "0.3", True), ("\\frac{1}{3}", "0.3333333333333333", False),
 ("1/3", "\\frac{2}{6}", True), ("-1e400", "18", False),
 ("10 - 5", "5", True), ("- 5 apples", "5", True), ("- $5 each", "5", True),
]
bad = 0
for t, g, want in C:
    got = S.equals_gold(S.last_number(t), g)
    ok = got == want
    bad += not ok
    print(f"{'OK  ' if ok else 'FAIL'} text={t!r:48} gold={g!r:8} want={want} got={got} parsed={S.last_number(t)!r}")
print(f"{len(C)} cases", "ALL_PASS" if not bad else f"{bad} FAIL")

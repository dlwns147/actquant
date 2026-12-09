"""launch_2 issue 1 (exec_3): results/clock.json's eligibility field was written by the exec_1 clock.py with a +1
token (10,497). The registered count is 4096 + 1024 + D_max = 10,496 (the final decode step has no target). This
rewrites only that field and its note from the stored D values (h, D, windows unchanged; no GPU rerun), keeping the old
value under min_tokens_eligible_exec1. usage: python code/elig_v3.py results/clock.json"""
import json, sys
p = sys.argv[1]
c = json.load(open(p))
L = 4096 + 1024 + max(v["D"] for v in c.values() if isinstance(v, dict))
assert c["D_max"] + 5120 == L
if "min_tokens_eligible_exec1" not in c:
    c["min_tokens_eligible_exec1"] = c["min_tokens_eligible"]
c["min_tokens_eligible"] = L
c["note"] = ("eligibility uses the larger D of the two models so that one frozen panel serves both; the registered "
             "4096 + 1024 + D tokens (launch_2 issue 1, exec_3: the final decode step has no target, no +1; the exec_1 "
             "value is kept as min_tokens_eligible_exec1)")
json.dump(c, open(p, "w"), indent=1)
print("min_tokens_eligible", c["min_tokens_eligible_exec1"], "->", L)

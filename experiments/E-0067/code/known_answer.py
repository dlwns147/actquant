"""Known-answer contrast for analysis.py: copies the smoke raw rows of 2 items to 100 synthetic items (ids 0..99) with
set outcomes: gga-rtn correct on 20, gga+pw-rtn correct on those 20 + 18 more (expected pw - rtn = +0.18, discordant
18 / 0), gga-weyl on 30 (rtn's 20 + 10; expected weyl - rtn = +0.10), fp on 60 (expected fp - weyl = +0.30)."""
import json, os, shutil, sys
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(f"{dst}/raw", exist_ok=True)
sets = {"fp": range(60), "gga-rtn": range(20), "gga-weyl": range(30), "gga+pw-rtn": range(38), "gga+pw-weyl": range(40), "pace48": range(25)}
for arm, good in sets.items():
    r0 = json.loads(open(f"{src}/raw/{arm}.jsonl").readline())
    with open(f"{dst}/raw/{arm}.jsonl", "w") as f:
        for i in range(100):
            r = dict(r0, idx=i, correct=i in good, hit_cap=i not in good, ftype="correct" if i in good else "cap_open_think")
            f.write(json.dumps(r) + "\n")
    shutil.copy(f"{src}/raw/{arm}.info.json", f"{dst}/raw/{arm}.info.json")

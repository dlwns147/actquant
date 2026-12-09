"""Known-answer contrast for analysis.py: the smoke rows of item 1 copied to 100 synthetic items (ids 0..99) with set
outcomes per arm (greedy): F correct on 0..49, S on 0..39, gpw on 5..49, U on 0..29, bf16 on 0..69; every other item
cap_open_think. Expected: F - S acc +0.10 (10 / 0), cap_open_think -0.10; hw95 at 300 = 1.96 sqrt(.1 .9 100/99)/sqrt(300)
= 0.0341; F - gpw acc +0.05 (5 / 0), hw 1.96 sqrt(.05 .95 100/99)/sqrt(300) = 0.0248; condition (b) met, (a) met."""
import json, os, shutil, sys
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(f"{dst}/raw/greedy", exist_ok=True)
sets = {"F": range(50), "S": range(40), "gpw": range(5, 50), "U": range(30), "bf16": range(70)}
for arm, good in sets.items():
    r0 = json.loads(open(f"{src}/raw/greedy/{arm}.jsonl").readline())
    with open(f"{dst}/raw/greedy/{arm}.jsonl", "w") as f:
        for i in range(100):
            f.write(json.dumps(dict(r0, idx=i, correct=i in good, hit_cap=i not in good,
                                    ftype="correct" if i in good else "cap_open_think")) + "\n")
    shutil.copy(f"{src}/raw/greedy/{arm}.info.json", f"{dst}/raw/greedy/{arm}.info.json")

"""E-0054 known-answer contrast for the acceptance estimand (ours - published) through code/finalize.py.

Builds a fake results root (argv[1]) from the hybridquant repo's published per-problem GSM8K rows (4B, seed 0):
  gsm8k/4b_s8.jsonl <- published Kfp_Vfp_Sint8g128 rows   -> expected ours = 0.345, ours - published = 0.000, reproduced True
  gsm8k/4b_fp.jsonl <- published Kfp_Vfp_Sint8g128 rows   -> expected ours = 0.345, ours - published(0.600) = -0.255,
                                                             reproduced False (outside [0.532, 0.668])
then runs finalize.py --require-full on it and checks the values.
"""
import json, os, subprocess, sys
root = sys.argv[1]
os.makedirs(f"{root}/gsm8k", exist_ok=True)
rows = [json.loads(l) for l in open("/SSD/actquant_rloop/E-0054/hybridquant/results/r2_gsm8k_4b.jsonl")]
s8 = [r for r in rows if r["label"] == "Kfp_Vfp_Sint8g128" and r["seed"] == 0]
for name in ("4b_s8", "4b_fp"):
    with open(f"{root}/gsm8k/{name}.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in s8)
subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "finalize.py"), "--root", root, "--require-full"],
               check=True, capture_output=True)
acc = {r["baseline"]: r for r in json.load(open(f"{root}/metrics.json"))["acceptance"] if r["model"] == "4b"}
out = []
for b, exp_ours, exp_diff, exp_rep in (("HybridQuant GSM8K s8", 0.345, 0.0, True), ("HybridQuant GSM8K fp", 0.345, -0.255, False)):
    r = acc[b]
    d = r["ours"] - r["published"]
    ok = abs(r["ours"] - exp_ours) < 1e-9 and abs(d - exp_diff) < 1e-9 and r["reproduced"] == exp_rep
    out.append(dict(case=b, n=r["n"], expected_ours=exp_ours, ours=r["ours"], expected_diff=exp_diff, diff=round(d, 6),
                    expected_reproduced=exp_rep, reproduced=r["reproduced"], pass_=ok))
print(json.dumps(out, indent=1))
sys.exit(0 if all(o["pass_"] for o in out) else 1)

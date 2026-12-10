"""Known-answer contrast: synthetic raw files -> code/analyze.py. Layer l: T = .01 l, R = .006 l; arms vs gga:
lam1 -.02, lam10 +.01, layer0 -.01 -> lam1 wins both contrasts, lam10 none; decision True."""
import sys, os, json, subprocess, numpy as np
D = sys.argv[1]; g = np.random.default_rng(0)
for m in ("item2", "item4"): os.makedirs(f"{D}/raw/{m}", exist_ok=True)
def put(m, sp, n, off, b): np.savez(f"{D}/raw/{m}/{sp}.{n}.npz", docs=np.array([f"{s}-{sp}{i}" for s in ("pg19", "freelaw") for i in range(16)]), nll=b + off, margin=np.ones((32, 2048)), argmax=np.zeros((32, 2048), int))
for sp in ("alloc", "held"):
    b = g.normal(2, 1, (32, 2048)); put("item2", sp, "fp", 0, b)
    for l in range(24): put("item2", sp, f"pert{l}", .01 * l, b); put("item2", sp, f"kvswap{l}", .004 * l, b)
put("item4", "held", "fp", 0, b)
for a, o in (("gga", .05), ("lam1", .03), ("lam10", .06), ("layer0", .04)): put("item4", "held", a, o + g.normal(0, .001, (32, 1)), b)
subprocess.run([sys.executable, "code/analyze.py", D], check=True, stdout=subprocess.DEVNULL)
M = json.load(open(D + "/metrics.json"))
exp = dict(T10=.1, R10=.06, rest10=.04, lam1_gga=-.02, lam10_gga=.01, lam1_layer0=-.01)
act = dict(T10=M["item2"]["10"]["T"][0], R10=M["item2"]["10"]["R"][0], rest10=M["item2"]["10"]["rest"][0], lam1_gga=M["pairs"]["lam1-gga"]["all"][0], lam10_gga=M["pairs"]["lam10-gga"]["all"][0], lam1_layer0=M["pairs"]["lam1-layer0"]["all"][0])
for k in exp: assert abs(exp[k] - act[k]) < 1e-3, (k, exp[k], act[k])
assert M["decision"]["per_arm"] == {"lam1": True, "lam10": False}
print("known answer PASS", {k: (exp[k], round(act[k], 5)) for k in exp}, M["decision"]["per_arm"])

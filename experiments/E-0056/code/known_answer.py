"""E-0056 known-answer checks (CPU), results -> <out>/known_answer.json
    python3 -u known_answer.py --out results/smoke/known_answer
1. Exact McNemar fixtures with hand-computed p: (b, c) = (10, 2) -> 2 * 79/4096; (6, 0) -> 2/64; (5, 0) -> 2/32; (3, 3) -> 1.
2. Tango score interval vs an independent computation: restricted MLE by numerical maximisation of the multinomial
   likelihood (scipy bounded minimize_scalar) and the interval by a fine grid scan of |Z| <= 1.96; plus properties
   (contains the estimate; (b, c) and (c, b) mirror; b = c = 0 brackets 0).
3. Arm fixtures through aggregate.py (fake arms files, 300 events) with known differences:
   A: qkS 0.60, kcG 0.30, qkR 0.20, kG 0.50, kR 0.20 -> qkS-kcG = +0.30 (b 90, c 0), WIN-query and WIN-KVgroup; every qkS
      rescue crosses with P = +2, C = 0 -> unique_P = 1 -> pre-compression score advances.
   B: kcG 0.60, qkS 0.30, kG 0.30, qkR 0.30, kR 0.30 -> qkS-kcG = -0.30, KILL-cache (and KILL-random: diffs 0).
   score.py is then run on each fixture's per_unit.jsonl (separately, by smoke.sh)."""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats56 as ST

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
args = ap.parse_args()
OUT = Path(args.out).resolve()
OUT.mkdir(parents=True, exist_ok=True)
res = {"mcnemar": [], "tango": [], "fixtures": {}}
ok = True

for b, c, want in ((10, 2, 2 * 79 / 4096), (6, 0, 2 / 64), (5, 0, 2 / 32), (3, 3, 1.0)):
    got = ST.mcnemar_exact(b, c)
    res["mcnemar"].append(dict(b=b, c=c, expected=want, got=got, ok=abs(got - want) < 1e-12))
    ok &= res["mcnemar"][-1]["ok"]

from scipy.optimize import minimize_scalar


def z_numeric(b, c, n, delta):
    d = n - b - c
    lo, hi = max(0.0, -delta) + 1e-12, (1 - delta) / 2 - 1e-12
    if hi <= lo:
        x = lo
    else:
        def nll(x):
            p10, p01, pc = x + delta, x, 1 - 2 * x - delta
            return -sum(k * math.log(max(p, 1e-300)) for k, p in ((b, p10), (c, p01), (d, pc)) if k)
        x = minimize_scalar(nll, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-13)).x
    var = n * (2 * x + delta * (1 - delta))
    return (b - c - n * delta) / math.sqrt(var) if var > 0 else math.copysign(math.inf, b - c - n * delta)


def ci_grid(b, c, n, step=1e-4):
    ins = [k * step for k in range(int(-1 / step) + 1, int(1 / step)) if abs(z_numeric(b, c, n, k * step)) <= ST.Z975]
    return min(ins), max(ins)


for b, c, n in ((90, 0, 300), (30, 10, 300), (12, 5, 40), (0, 0, 50), (5, 12, 40), (3, 0, 10)):
    lo, hi = ST.tango_ci(b, c, n)
    glo, ghi = ci_grid(b, c, n)
    est = (b - c) / n
    r = dict(b=b, c=c, n=n, est=est, ci=[lo, hi], grid_ci=[glo, ghi],
             ok=abs(lo - glo) < 2e-4 and abs(hi - ghi) < 2e-4 and lo <= est <= hi)
    res["tango"].append(r)
    ok &= r["ok"]
m1, m2 = ST.tango_ci(12, 5, 40), ST.tango_ci(5, 12, 40)
mirror = abs(m1[0] + m2[1]) < 1e-8 and abs(m1[1] + m2[0]) < 1e-8
z0 = ST.tango_ci(0, 0, 50)
res["tango_props"] = dict(mirror=mirror, zero_case=z0, zero_brackets_0=z0[0] < 0 < z0[1])
ok &= mirror and z0[0] < 0 < z0[1]


def fixture(name, rates, stage_cross):
    d = OUT / name
    (d / "arms").mkdir(parents=True, exist_ok=True)
    (d / "gen").mkdir(parents=True, exist_ok=True)
    (d / "heads").mkdir(parents=True, exist_ok=True)
    S = [[20, h] for h in range(16)]
    (d / "heads" / "heads.json").write_text(json.dumps(dict(S=S)))
    N = 300
    rows = []
    for u in range(N):
        a = u % 10
        arms = {}
        for g, rate in rates.items():
            recd = u < int(round(rate * N))
            m = dict(m_pre=[-1.0] * 16, m_read=[-1.0] * 16, m_pre_mean=-1.0, m_read_mean=-1.0)
            if g in ("qkS", "kG") and recd and stage_cross:
                m = dict(m_pre=[1.0] * 16, m_read=[1.0] * 16, m_pre_mean=1.0, m_read_mean=1.0)
            arms[g] = dict(recovered=recd, status="ok" if recd else "bad", replay_text="x",
                           summary=dict(gold_lp=-1.0, gold_str="a", top5_str=["a"], top5_lp=[-1.0], margin=0.5), **m)
        rows.append(dict(alloc=a, item=u, budget="5.155" if a < 5 else "5.762", name=f"alloc{a}",
                         divergence_type="splice", layer=20, r0_reproduces=True, arms=arms))
    for a in range(10):
        with open(d / "arms" / f"arms_{a}.jsonl", "w") as f:
            for r in rows:
                if r["alloc"] == a:
                    f.write(json.dumps(r) + "\n")
        (d / "gen" / f"gen_{a}.jsonl").write_text("")
    subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "aggregate.py"), "--gen", str(d / "gen"),
                    "--arms", str(d / "arms"), "--heads", str(d / "heads"), "--out", str(d)], check=True,
                   stdout=subprocess.DEVNULL)
    return json.loads((d / "registered_verdict.json").read_text())


A = fixture("A", dict(r0=0.0, qkS=0.6, kG=0.5, kcG=0.3, kR=0.2, qkR=0.2, full_qk=0.7), True)
ra = dict(diff_qkS_kcG=A["tests"]["qkS-kcG"]["diff"], b=A["tests"]["qkS-kcG"]["b"], c=A["tests"]["qkS-kcG"]["c"],
          verdict=A["verdict"], levels=A["levels"], stage_qkS=A["stage_attribution"]["qkS"])
ra["ok"] = (abs(ra["diff_qkS_kcG"] - 0.30) < 1e-12 and ra["b"] == 90 and ra["c"] == 0 and A["verdict"] == "WIN"
            and "WIN-KVgroup" in A["levels"] and any(l.startswith("WIN-query") for l in A["levels"])
            and A["stage_attribution"]["qkS"]["frac_unique_P"] == 1.0
            and A["stage_attribution"]["qkS"]["advances"] == "pre-compression margin score")
B = fixture("B", dict(r0=0.0, qkS=0.3, kG=0.3, kcG=0.6, kR=0.3, qkR=0.3, full_qk=0.7), False)
rb = dict(diff_qkS_kcG=B["tests"]["qkS-kcG"]["diff"], verdict=B["verdict"], levels=B["levels"],
          stage_qkS=B["stage_attribution"]["qkS"])
rb["ok"] = (abs(rb["diff_qkS_kcG"] + 0.30) < 1e-12 and B["verdict"] == "KILL" and "KILL-cache" in B["levels"]
            and "KILL-random" in B["levels"] and B["stage_attribution"]["qkS"]["advances"] == "none")
res["fixtures"] = dict(A=ra, B=rb)
ok &= ra["ok"] and rb["ok"]
res["all_ok"] = bool(ok)
(OUT / "known_answer.json").write_text(json.dumps(res, indent=1))
print(json.dumps(dict(all_ok=res["all_ok"], mcnemar=[r["ok"] for r in res["mcnemar"]], tango=[(r["ci"], r["grid_ci"]) for r in res["tango"]],
                      A=ra, B=rb), default=str))

"""Known-answer contrast through the production aggregate (code/aggregate.py) on synthetic streams.

Synthetic 4B run, h = 59.5 (clock windows), 40 docs per source, S = 6400. fp NLL random; in the post-release window
W20_40 the per-doc excess is planted: case A pert +0.010, kvswap +0.003, recip +0.007 (+ per-doc noise, demeaned
within source) -> T = 0.010, R = 0.007, F_rm = 0.70, F_car = 0.70 -> PRICE + DOMINANT-KV on both -> WIN (win flag 1).
Case B pert +0.001, kvswap +0.0005, recip +0.0005 -> T hi < tau -> NO-PRICE on both -> KILL (kill flag 1).
Case C (negative T on freelaw): pg19 as A, freelaw pert -0.001 -> HOLD (no carrier label on freelaw).
usage: python code/known_answer.py <out dir>
"""
import json
import os
import subprocess
import sys

import numpy as np

TR, S, P = 1024, 6400, 4096
h = 59.5
a0, b0 = int(round(20 * h)), int(round(40 * h))


def make(raw, plant, seed):
    os.makedirs(raw, exist_ok=True)
    r = np.random.default_rng(seed)
    n = 80
    src = np.array(["pg19"] * 40 + ["freelaw"] * 40)
    fp = r.gamma(2, 1, (n, S)).astype(np.float32)
    arr = {"fp.nll": fp}
    for s in ("pert", "kvswap", "recip"):
        x = fp.copy()
        for so in ("pg19", "freelaw"):
            m = src == so
            z = r.normal(0, abs(plant[so][s]) * 0.3 + 1e-4, (m.sum(), 1)); z -= z.mean()
            x[m, TR + a0:TR + b0] += (plant[so][s] + z).astype(np.float32)
        if s != "pert":
            x[:, :TR] = np.nan
        arr[f"{s}.nll"] = x
    full = {}
    for k, v in arr.items():
        s = k.split(".")[0]
        full[f"{s}.nll"] = v
        full[f"{s}.margin"] = np.ones((n, S), np.float16)
        full[f"{s}.argmax"] = np.zeros((n, S), np.int32)
    docs = np.array([f"{src[i]}-{i}" for i in range(n)])
    np.savez_compressed(os.path.join(raw, "batch0.npz"), docs=docs, **full)
    json.dump(dict(model="4b", S=S, timing=[dict(batch=0, B=n, stream="fp", steps=S, sec=1.0)], gpu="none", max_mem_gb=0,
                   docs=[dict(doc=d, source=d.split("-")[0]) for d in docs]), open(os.path.join(raw, "run.json"), "w"))


def main(out):
    clock = os.path.join(out, "ka_clock.json")
    json.dump({"4b": dict(h=h)}, open(clock, "w"))
    A = dict(pert=.010, kvswap=.003, recip=.007)
    B = dict(pert=.001, kvswap=.0005, recip=.0005)
    Cf = dict(pert=-.001, kvswap=-.0005, recip=.0005)
    cases = {"A_WIN": (dict(pg19=A, freelaw=A), "WIN"), "B_KILL": (dict(pg19=B, freelaw=B), "KILL"),
             "C_HOLD_negT": (dict(pg19=A, freelaw=Cf), "HOLD")}
    res, ok = {}, True
    for i, (name, (plant, exp)) in enumerate(cases.items()):
        raw, o = os.path.join(out, f"ka_raw_{name}"), os.path.join(out, f"ka_out_{name}")
        make(raw, plant, i)
        subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "aggregate.py"), "--raw", f"4b={raw}",
                        "--clock", clock, "--out", o], check=True, stdout=subprocess.DEVNULL)
        M = json.load(open(os.path.join(o, "metrics.json")))
        st = M["models"]["4b"]["stats"]["pert"]["W20_40"]
        got = {s: {k: st[s][k]["value"] for k in ("T", "R", "F_rm", "F_car")} | dict(labels=st[s]["labels"])
               for s in ("pg19", "freelaw")}
        flags = {}
        for ln in open(os.path.join(o, "per_unit.jsonl")):
            r = json.loads(ln)
            if r["metric"].startswith("verdict_"):
                flags.setdefault(r["metric"], set()).add(r["value"])
        c = M["claim"]
        exp_vals = {s: dict(T=plant[s]["pert"], R=plant[s]["pert"] - plant[s]["kvswap"],
                            F_rm=1 - plant[s]["kvswap"] / plant[s]["pert"], F_car=plant[s]["recip"] / plant[s]["pert"])
                    for s in plant}
        vals_ok = all(abs(got[s][k] - exp_vals[s][k]) <= 1e-4 * max(1, abs(exp_vals[s][k]) * 100)
                      for s in plant for k in exp_vals[s])
        flag_ok = flags == {"verdict_win_flag": {float(exp == "WIN")}, "verdict_kill_flag": {float(exp == "KILL")}}
        res[name] = dict(expected_verdict=exp, verdict=c["verdict"], expected=exp_vals, actual=got,
                         flags={k: sorted(v) for k, v in flags.items()}, values_ok=vals_ok, flags_ok=flag_ok,
                         pass_=bool(c["verdict"] == exp and vals_ok and flag_ok))
        ok &= res[name]["pass_"]
    res["all_pass"] = bool(ok)
    json.dump(res, open(os.path.join(out, "known_answer.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])

"""Known-answer contrast through the production aggregate (code/aggregate.py) on synthetic streams.

Synthetic 4B run, h = 59.5 (clock windows), 40 docs per source, S = 6400. fp NLL random; in the post-release window
W20_40 the per-doc excess is planted: case A pert +0.010, kvswap +0.003, recip +0.007 (+ per-doc noise, demeaned
within source) -> T = 0.010, R = 0.007, F_rm = 0.70, F_car = 0.70 -> PRICE + DOMINANT-KV on both -> WIN (win flag 1).
Case B pert +0.001, kvswap +0.0005, recip +0.0005 -> T hi < tau -> NO-PRICE on both -> KILL (kill flag 1).
Case C (negative T on freelaw): pg19 as A, freelaw pert -0.001 -> HOLD (no carrier label on freelaw; F_rm / F_car
omitted there, R = -0.0005 and C = +0.0005 nats/token reported with intervals).
Case D (exec_2, launch_1 issue 3): W20_40 as B (both sources below tau -> KILL) and in W5_10 the A pattern scaled to
+0.0015 / +0.00045 / +0.00105 (below tau, T lo > 0, F_rm 0.70, F_car 0.70) -> revival flag 1 while the verdict is KILL;
W5_10 gets no pricing label.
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
WB = {"W20_40": (a0, b0), "W5_10": (int(round(5 * h)), int(round(10 * h)))}


def make(raw, plant, seed):
    """plant {source: {stream: excess}} in W20_40, or {window: {source: {stream: excess}}}."""
    if "pg19" in plant:
        plant = {"W20_40": plant}
    os.makedirs(raw, exist_ok=True)
    r = np.random.default_rng(seed)
    n = 80
    src = np.array(["pg19"] * 40 + ["freelaw"] * 40)
    fp = r.gamma(2, 1, (n, S)).astype(np.float32)
    arr = {"fp.nll": fp}
    for s in ("pert", "kvswap", "recip"):
        x = fp.copy()
        for w, pw in plant.items():
            w0, w1 = WB[w]
            for so in ("pg19", "freelaw"):
                m = src == so
                z = r.normal(0, abs(pw[so][s]) * 0.3 + 1e-5, (m.sum(), 1)); z -= z.mean()
                x[m, TR + w0:TR + w1] += (pw[so][s] + z).astype(np.float32)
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
    A5 = dict(pert=.0015, kvswap=.00045, recip=.00105)
    cases = {"A_WIN": (dict(pg19=A, freelaw=A), "WIN"), "B_KILL": (dict(pg19=B, freelaw=B), "KILL"),
             "C_HOLD_negT": (dict(pg19=A, freelaw=Cf), "HOLD"),
             "D_KILL_revival": ({"W20_40": dict(pg19=B, freelaw=B), "W5_10": dict(pg19=A5, freelaw=A5)}, "KILL")}
    exp_revival = {"A_WIN": 0, "B_KILL": 0, "C_HOLD_negT": 0, "D_KILL_revival": 1}
    res, ok = {}, True
    for i, (name, (plant, exp)) in enumerate(cases.items()):
        raw, o = os.path.join(out, f"ka_raw_{name}"), os.path.join(out, f"ka_out_{name}")
        make(raw, plant, i)
        subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "aggregate.py"), "--raw", f"4b={raw}",
                        "--clock", clock, "--out", o], check=True, stdout=subprocess.DEVNULL)
        M = json.load(open(os.path.join(o, "metrics.json")))
        st = M["models"]["4b"]["stats"]["pert"]["W20_40"]
        got = {s: {k: st[s][k]["value"] for k in ("T", "R", "C", "F_rm", "F_car") if k in st[s]}
               | {k + "_ci": [st[s][k]["lo"], st[s][k]["hi"]] for k in ("R", "C")} | dict(labels=st[s]["labels"])
               for s in ("pg19", "freelaw")}
        flags = {}
        for ln in open(os.path.join(o, "per_unit.jsonl")):
            r = json.loads(ln)
            if r["metric"].startswith("verdict_"):
                flags.setdefault(r["metric"], set()).add(r["value"])
        c = M["claim"]
        p20 = plant.get("W20_40", plant)
        exp_vals = {}
        for s in ("pg19", "freelaw"):
            q = p20[s]
            exp_vals[s] = dict(T=q["pert"], R=q["pert"] - q["kvswap"], C=q["recip"])
            if st[s]["T"]["lo"] > 0:       # fractions only when T lo95 > 0
                exp_vals[s].update(F_rm=1 - q["kvswap"] / q["pert"], F_car=q["recip"] / q["pert"])
        vals_ok = all(k in got[s] and abs(got[s][k] - exp_vals[s][k]) <= 1e-4 * max(1, abs(exp_vals[s][k]) * 100)
                      for s in exp_vals for k in exp_vals[s])
        # fractions omitted exactly where T lo95 <= 0; R and C intervals present there
        frac_ok = all((("F_rm" in got[s]) == (st[s]["T"]["lo"] > 0)) and (("F_car" in got[s]) == (st[s]["T"]["lo"] > 0))
                      and None not in got[s]["R_ci"] + got[s]["C_ci"] for s in ("pg19", "freelaw"))
        if name == "C_HOLD_negT":
            frac_ok &= "F_rm" not in got["freelaw"] and "F_car" not in got["freelaw"] and got["freelaw"]["labels"]["carrier"] is None
        # pricing only at W20_40; revival flag from W5_10 T lo and carrier labels
        st5 = M["models"]["4b"]["stats"]["pert"]["W5_10"]
        unpriced_ok = all(st5[s]["labels"]["pricing"] is None and st5[s]["labels"]["no_tail"] is None for s in st5)
        rv = M["revival_W5_10"]
        rev_ok = rv["flag"] == exp_revival[name]
        w5 = {s: dict(T=[st5[s]["T"]["lo"], st5[s]["T"]["hi"]], carrier=st5[s]["labels"]["carrier"]) for s in ("pg19", "freelaw")}
        flag_ok = flags == {"verdict_win_flag": {float(exp == "WIN")}, "verdict_kill_flag": {float(exp == "KILL")}}
        res[name] = dict(expected_verdict=exp, verdict=c["verdict"], expected=exp_vals, actual=got,
                         flags={k: sorted(v) for k, v in flags.items()}, values_ok=vals_ok, flags_ok=flag_ok,
                         fractions_ok=bool(frac_ok), unpriced_W5_10_ok=bool(unpriced_ok),
                         revival_expected=exp_revival[name], revival=rv, W5_10=w5, revival_ok=bool(rev_ok),
                         pass_=bool(c["verdict"] == exp and vals_ok and flag_ok and frac_ok and unpriced_ok and rev_ok))
        ok &= res[name]["pass_"]
    res["all_pass"] = bool(ok)
    json.dump(res, open(os.path.join(out, "known_answer.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])

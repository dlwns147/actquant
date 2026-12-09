"""Constructed-outcome tests for aggregate.decide / _ci_R / validate (n = 300 items; arm k correct on the first c_k items,
so lower arms' successes are shared with higher arms)."""
import json, os, shutil, subprocess, sys
import numpy as np
import aggregate as G

N = 300

def first(c):
    v = np.zeros(N); v[:c] = 1; return v

def case(rtn, weyl, ef, ef62, pace, cap_weyl_extra=0.0, phase_ok=True, cap_counts=None):
    acc = {"rtn8": first(rtn), "weyl8": first(weyl), "ef8": first(ef), "ef62": first(ef62), "pace48": first(pace)}
    cap = {k: 1 - v for k, v in acc.items()}
    if cap_weyl_extra:  # weyl8 cap rate set to ef8's + cap_weyl_extra (cap flags only; accuracy unchanged)
        cap["weyl8"] = (np.arange(N) >= N - round((cap["ef8"].mean() + cap_weyl_extra) * N)).astype(float)
    if cap_counts:      # explicit cap-hit counts per arm
        for k, c in cap_counts.items():
            cap[k] = (np.arange(N) >= N - c).astype(float)
    return G.decide(acc, cap, phase_identity_ok=phase_ok)

T = [  # name, case args, kwargs, want decision
    ("WIN", (90, 174, 180, 90, 180), {}, "WIN"),
    ("WIN with pace48 above weyl8 (adoption not decided here)", (90, 174, 180, 90, 195), {}, "WIN"),
    ("KILL", (90, 95, 180, 90, 180), {}, "KILL"),
    ("HOLD (R = 0.5)", (90, 135, 180, 90, 180), {}, "HOLD"),
    ("HOLD (R = 0.7)", (90, 153, 180, 90, 180), {}, "HOLD"),
    ("INCONCLUSIVE (gap 0.033)", (90, 89, 100, 90, 100), {}, "INCONCLUSIVE"),
    ("cap rule blocks WIN -> HOLD", (90, 174, 180, 90, 180), {"cap_weyl_extra": 0.1}, "HOLD"),
    ("phase identity failed -> INCONCLUSIVE", (90, 174, 180, 90, 180), {"phase_ok": False}, "INCONCLUSIVE"),
    # exec_2 fix 2: exact boundaries decided on integer counts
    ("gap exactly 0.10 (EF 90, RTN 60 shared, Weyl = EF) -> WIN, R = 1", (60, 90, 90, 60, 90), {}, "WIN"),
    ("gap 0.0967 (EF 89, RTN 60) -> INCONCLUSIVE", (60, 89, 89, 60, 89), {}, "INCONCLUSIVE"),
    ("R exactly 0.8, cap gap exactly 0.05 -> WIN", (90, 170, 190, 90, 190), {"cap_counts": {"weyl8": 125, "ef8": 110}}, "WIN"),
    ("R exactly 0.8, cap gap 16/300 > 0.05 -> HOLD", (90, 170, 190, 90, 190), {"cap_counts": {"weyl8": 126, "ef8": 110}}, "HOLD"),
    ("R 0.79 -> HOLD", (90, 169, 190, 90, 190), {"cap_counts": {"weyl8": 110, "ef8": 110}}, "HOLD"),
    ("R exactly 0.3 -> KILL", (90, 120, 190, 90, 190), {}, "KILL"),
    ("R 0.31 -> HOLD", (90, 121, 190, 90, 190), {}, "HOLD"),
]
ok = True
for name, args, kw, want in T:
    r = case(*args, **kw)
    good = r["decision"] == want
    ok &= good
    print(f"{name:62s} R={r['R']:.3f} ci={[round(x, 3) for x in r['R_ci95']]} gap={r['gap_ef8_rtn8']['diff_count']}/{N} "
          f"ci_lo={r['gap_ef8_rtn8']['ci95'][0]:.3f} cap w/e={r['cap_counts']['weyl8']}/{r['cap_counts']['ef8']} "
          f"zero-den {r['R_zero_denominator_resamples']} neg-den {r['R_negative_denominator_resamples']} -> {r['decision']} {'OK' if good else 'FAIL'}")
# float check that motivated fix 2: 0.3 - 0.2 < 0.10 in floating point
print(f"float: 90/300 - 60/300 = {90/300 - 60/300!r} (>= 0.10: {90/300 - 60/300 >= 0.10}); integer: 10*30 >= 300: {10*30 >= 300}")

# exec_2 fix 3: _ci_R keeps negative-denominator ratios; zero denominators count against both endpoints
dd = np.array([5] * 9000 + [-1] * 700 + [2] * 300); dn = np.array([4] * 9000 + [2] * 700 + [1] * 300)   # ratios 0.8, -2, 0.5
ci, nz, nn = G._ci_R(dn, dd)
want_lo = float(np.percentile(dn / dd, 2.5))
t1 = nz == 0 and nn == 700 and ci[0] == want_lo == -2.0
print(f"_ci_R negative tail kept: ci={ci} (expected lower {want_lo}; old denb>0 filter would give 0.5) zero {nz} neg {nn} {'OK' if t1 else 'FAIL'}")
dd2 = np.array([5] * 9800 + [0] * 200); dn2 = np.array([4] * 9800 + [1] * 200)        # 2% zero denominators
ci2, nz2, _ = G._ci_R(dn2, dd2)
t2 = nz2 == 200 and ci2 == [0.8, 0.8]
dd3 = np.array([5] * 9700 + [0] * 300); dn3 = np.array([4] * 9700 + [1] * 300)        # 3% zero denominators
ci3, nz3, _ = G._ci_R(dn3, dd3)
t3 = nz3 == 300 and ci3[0] == -np.inf and ci3[1] == np.inf
print(f"_ci_R 2% zero-den: ci={ci2} {'OK' if t2 else 'FAIL'}; 3% zero-den: ci={ci3} {'OK' if t3 else 'FAIL'}")
ok &= t1 and t2 and t3

# exec_2 fix 5: --full validation, nothing written on failure
import items as I
TEST = I.ids_for("test")
TMP = "/SSD/actquant_rloop/work/rloop/experiments/E-0064/results/smoke/_tmp_validate"

def write_raw(d, mutate=None):
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    for mdl in G.MODELS:
        for arm in G.ARMS:
            rows = [{"model": mdl, "arm": arm, "idx": i, "split": "test", "gold": "1", "answer": "1", "answer_any": "1",
                     "correct": k < 150, "ftype": "correct" if k < 150 else "cap_open_think", "n_tokens": 10,
                     "stopped": True, "stop_token": 248046, "hit_cap": k >= 150, "repeat_ratio": 0.0, "ent_mean": 0.1,
                     "margin_median": 5.0} for k, i in enumerate(TEST)]
            if mutate:
                rows = mutate(mdl, arm, rows)
            if rows is not None:
                open(os.path.join(d, f"{mdl}_{arm}.jsonl"), "w").writelines(json.dumps(r) + "\n" for r in rows)

V = [("complete", None, 0),
     ("4B/weyl8 one id missing", lambda m, a, r: r[:-1] if (m, a) == ("4B", "weyl8") else r, 2),
     ("2B/fp missing file", lambda m, a, r: None if (m, a) == ("2B", "fp") else r, 2),
     ("4B/rtn8 one row split train (mixed split)", lambda m, a, r: [dict(x, split="train") if k == 0 else x for k, x in enumerate(r)] if (m, a) == ("4B", "rtn8") else r, 2),
     ("4B/ef8 duplicate id replacing another", lambda m, a, r: r[:-1] + [r[0]] if (m, a) == ("4B", "ef8") else r, 2)]
for name, mut, want_rc in V:
    out = os.path.join(TMP, "out"); raw = os.path.join(TMP, "raw")
    shutil.rmtree(out, ignore_errors=True)
    write_raw(raw, mut)
    p = subprocess.run([sys.executable, "aggregate.py", out, "--full", "--raw", raw, "RUNID"], capture_output=True, text=True)
    files = sorted(os.listdir(out)) if os.path.exists(out) else []
    good = p.returncode == want_rc and (files if want_rc == 0 else not files)
    if want_rc == 0:
        good = good and "finalize.done" in files and "per_unit.jsonl" in files
    ok &= bool(good)
    msg = [l for l in p.stdout.splitlines() if "VALIDATION" in l or l.startswith("  ")][:3]
    print(f"--full {name:45s} rc={p.returncode} written={files} {msg} {'OK' if good else 'FAIL'}")
# not --full: test rows refused
p = subprocess.run([sys.executable, "aggregate.py", os.path.join(TMP, "out2"), "--raw", os.path.join(TMP, "raw")], capture_output=True, text=True)
good = p.returncode == 2 and not os.path.exists(os.path.join(TMP, "out2"))
ok &= good
print(f"no --full with test rows rc={p.returncode} {'OK' if good else 'FAIL'}")
shutil.rmtree(TMP, ignore_errors=True)
print("ALL_PASS" if ok else "SOME_FAIL")

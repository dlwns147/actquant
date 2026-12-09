"""Refusal tests of cells76 / finalize76 / gate on copies in a temporary folder (no GPU): each planted fault must be refused.
usage: selftest76.py <tmpdir>   (reads results/raw/gsm and results/smoke)"""
import json, os, shutil, subprocess, sys
sys.dont_write_bytecode = True
import cells76 as C
T, E = sys.argv[1], f"{C.X}/E-0076"
ok = True
def fin(name, want, text, mut):
    global ok
    d = f"{T}/{name}"; shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(f"{E}/results/smoke/raw/gsm", f"{d}/raw", ignore=shutil.ignore_patterns("*.npz"))
    shutil.copytree(f"{C.X}/E-0068/results/smoke/raw/gsm", f"{d}/ref", ignore=shutil.ignore_patterns("*.npz"))
    shutil.copy(f"{E}/results/smoke/sanity.json", f"{d}/sanity.json")
    mut(d)
    r = subprocess.run([sys.executable, f"{E}/code/finalize76.py", "--raw", f"{d}/raw", "--refraw", f"{d}/ref", "--dest", f"{d}/out", "--sanity",
                        f"{d}/sanity.json", "--smoke_think_cap", "2048", "--think", ",".join(C.PRIMARY)], capture_output=True, text=True)
    good = (r.returncode == 0) == (want == 0) and text in r.stdout + r.stderr and (want == 0 or not os.path.exists(f"{d}/out"))
    ok &= good
    print("PASS" if good else "FAIL", "|", name, "| rc", r.returncode, "|", " ".join((r.stderr.strip() or r.stdout).split())[-230:])
    shutil.rmtree(d)
def rows(p, **kw):
    r = [dict(json.loads(l), **kw) for l in open(p)]; open(p, "w").writelines(json.dumps(x) + "\n" for x in r)
def jd(p, f):
    d = json.load(open(p)); f(d); json.dump(d, open(p, "w"))
fin("intact", 0, "problems []", lambda d: None)
fin("missing_w4_think", 1, "missing", lambda d: os.remove(f"{d}/ref/a4_think_sample.jsonl"))
fin("missing_bf16_greedy", 1, "missing", lambda d: os.remove(f"{d}/ref/a0_nothink_greedy.jsonl"))
fin("missing_w3awqgptq", 1, "missing", lambda d: os.remove(f"{d}/raw/w3-awqgptq_nothink_greedy.jsonl"))
fin("cap_1024_vs_2048", 1, "max_new", lambda d: rows(f"{d}/raw/w3-ar_think_sample.jsonl", max_new=1024))
fin("wrong_split", 1, "split", lambda d: rows(f"{d}/raw/w3-ar_nothink_greedy.jsonl", split="test"))
fin("one_row_short", 1, "not exactly", lambda d: open(f"{d}/raw/w3-ar_nothink_greedy.jsonl", "r+").truncate(len(open(f"{d}/raw/w3-ar_nothink_greedy.jsonl").readline().encode())))
fin("no_sanity", 1, "missing", lambda d: os.remove(f"{d}/sanity.json"))
fin("sanity_lacks_type", 1, "linear types", lambda d: jd(f"{d}/sanity.json", lambda s: s["w3-ar"]["by_type"].popitem()))
fin("other_weights_loaded", 1, "fingerprint", lambda d: jd(f"{d}/raw/w3-ar_nothink_greedy.info.json", lambda s: s["weights"].update(sha16_first16MiB="0" * 16)))
fin("other_state_rule", 1, "arm_spec", lambda d: jd(f"{d}/raw/w3-awqgptq_nothink_greedy.info.json", lambda s: s["arm_spec"].update(state="s8ef")))
def gate(name, keep, text):
    global ok
    d = f"{T}/{name}"; os.makedirs(d)
    for f in os.listdir(C.RAW):
        if f.endswith(".jsonl") and keep(f): shutil.copy(f"{C.RAW}/{f}", d)
    acc, bad = C.first_stage(d)
    good = any(text in b for b in bad); ok &= good
    print("PASS" if good else "FAIL", "|", name, "|", "; ".join(b.rsplit("/", 1)[-1] for b in bad)[:200]); shutil.rmtree(d)
gate("gate_empty", lambda f: False, "w3-ar_nothink_greedy")
gate("gate_missing_arm", lambda f: not f.startswith("w3-awqclip_"), "w3-awqclip_nothink_greedy")
gate("gate_missing_fallback", lambda f: "g32" not in f, "w2-awqclip-g32_nothink_greedy")
sys.exit(0 if ok else 1)

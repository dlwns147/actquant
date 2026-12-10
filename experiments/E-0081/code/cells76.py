"""E-0076 registered cells and their checks (used by gate76.py and finalize76.py; no torch). Every check returns a list of
problems; callers stop on any. A cell = one arm x (mode, decoder): E-0068's 300 test ids, registered cap, one arm label."""
import hashlib, json, math, os
X = "/SSD/actquant_rloop/work/rloop/experiments"
RAW, REFRAW = f"{X}/E-0076/results/raw/gsm", f"{X}/E-0068/results/raw/gsm"
META = f"{X}/E-0076/results/qweights"
PRIMARY = ["w3-awqgptq", "w3-awqclip", "w3-ar", "w2-awqclip", "w2-ar"]
NOTHINK = [("nothink", "greedy"), ("nothink", "sample")]
EP = NOTHINK + [("think", "sample")]
CAP = {"nothink": 1024, "think": 16384}
REFS = {"bf16": "a0", "w4": "a4"}          # E-0068 rows reused
GATE = 0.70
_items = json.load(open(f"{X}/E-0068/results/items.json"))
ITEMS = {"test": _items["ids"], "train": _items["smoke_ids"]}
SAN = lambda arm: {"w4": "w4-awqgptq(E-0068)", "w3-awqgptq": "w3-awqgptq(E-0068)"}.get(arm, arm)


def load_cell(d, label, mode, dec, split="test", cap=None):
    """-> (rows, problems); rows is [] when the cell is missing or wrong."""
    p = f"{d}/{label}_{mode}_{dec}.jsonl"
    if not os.path.exists(p):
        return [], [f"missing {p}"]
    try:
        r = [json.loads(l) for l in open(p) if l.strip()]
    except ValueError as e:
        return [], [f"unreadable (still being written?) {p}: {e}"]
    want = dict(arm=label, mode=mode, decoder=dec, split=split, max_new=cap or CAP[mode])
    bad = [f"{p}: {k} is {sorted({str(x.get(k)) for x in r})}, registered {v}" for k, v in want.items() if any(x.get(k) != v for x in r)]
    if sorted(x["idx"] for x in r) != sorted(ITEMS[split]):
        bad.append(f"{p}: {len(r)} rows / {len({x['idx'] for x in r})} ids, not exactly the {len(ITEMS[split])} registered {split} items")
    return ([] if bad else r), bad


def same_cell(x, y):
    """Problems that forbid pairing two cells (rows of the same endpoint)."""
    key = lambda rows: {(r["idx"], r["split"], r["mode"], r["decoder"], r["max_new"]) for r in rows}
    d = key(x) ^ key(y)
    return [f"unpairable {x[0]['arm']} vs {y[0]['arm']}: {len(d)} (item, split, mode, decoder, cap) keys differ, e.g. {sorted(d)[:2]}"] if d else []


def weight_path(arm):
    b = arm[1]
    return f"/SSD/huggingface/actquant_E-0068/qweights/w{b}.safetensors" if arm in ("w4", "w3-awqgptq") else f"/SSD/huggingface/actquant_E-0076/qweights/{arm}/w{b}.safetensors"


def sha16(p):
    return hashlib.sha256(open(p, "rb").read(1 << 24)).hexdigest()[:16]


def config(arm, d, eps, sha):
    """Runtime (info.json written by the run) and quantizer (meta json) against the registered arm. sha: expected weight fingerprint."""
    bad, a4 = [], json.load(open(f"{REFRAW}/a4_nothink_greedy.info.json"))
    for mode, dec in eps:
        p = f"{d}/{arm}_{mode}_{dec}.info.json"
        if not os.path.exists(p):
            bad.append(f"missing {p}"); continue
        i = json.load(open(p))
        for k, got, want in (("arm_spec", i["arm_spec"], dict(a4["arm_spec"], w=int(arm[1]))), ("pace_report", i.get("pace_report"), a4["pace_report"]),
                             ("weight fingerprint", i["weights"].get("sha16_first16MiB"), sha), ("n_linears", i["weights"].get("n_linears"), 200)):
            if got != want:
                bad.append(f"{p}: {k} is {got}, registered {want}")
    if arm == "w3-awqgptq":
        a6 = json.load(open(f"{REFRAW}/a6_nothink_greedy.info.json"))["weights"]["sha16_first16MiB"]
        if sha != a6:
            bad.append(f"w3-awqgptq weights {sha} are not E-0068 a6's {a6}")
    elif not os.path.exists(f"{META}/{arm}.json"):
        bad.append(f"missing {META}/{arm}.json")
    else:
        m = json.load(open(f"{META}/{arm}.json"))
        want = dict(bits=int(arm[1]), group=32 if arm.endswith("g32") else 128)
        if "-ar" in arm:
            want.update(iters=200, nsamples=128, seqlen=2048)
        bad += [f"{META}/{arm}.json: {k} is {m.get(k)}, registered {v}" for k, v in want.items() if m.get(k) != v]
    return bad


def first_stage(d=RAW):
    """-> (accuracy of every required arm, problems). Required: the five primary arms, and -g32 of a W2 arm below the gate."""
    acc, bad, todo = {}, [], list(PRIMARY)
    while todo:
        arm = todo.pop(0)
        got = {e: load_cell(d, arm, *e) for e in NOTHINK}
        for _, b in got.values():
            bad += b
        g = got[("nothink", "greedy")][0]
        if not g:
            continue
        acc[arm] = sum(x["correct"] for x in g) / len(g)
        if arm.startswith("w2-") and not arm.endswith("-g32") and acc[arm] < GATE:
            todo.append(arm + "-g32")
    return acc, bad


def sanity_problems(san, arms):
    """Every quantized set needs finite NLL and relative output error for every linear type."""
    bad, types = [], None
    if "nll" not in san.get("bf16", {}):
        bad.append("sanity: no bf16 NLL")
    for s in ["w4", *arms]:
        v = san.get(SAN(s))
        if v is None:
            bad.append(f"sanity: no entry for {s}"); continue
        t = v.get("by_type", {})
        types = types or set(t)
        nums = [v.get("nll"), v.get("rel_out_err_mean"), v.get("relerr_frob"), *t.values()]
        if len(t) != 10 or set(t) != types or len(v.get("per_linear", {})) != 200:
            bad.append(f"sanity {s}: {len(t)} linear types, {len(v.get('per_linear', {}))} linears (want 10, 200)")
        if any(x is None or not math.isfinite(x) for x in nums):
            bad.append(f"sanity {s}: missing or non-finite value")
        if not v.get("file_sha16"):
            bad.append(f"sanity {s}: no file_sha16")
    return bad

"""HumanEval+ grader for the published-number sanity check (arXiv 2610.39931 Table 1, HE+ base+plus).
Not the EvalPlus package (not installed; offline). Same rule as EvalPlus' base+plus pass: a completion passes when
its function returns, on every base_input and plus_input, the value the canonical solution returns (deep-copied
inputs; floats compared with numpy isclose at the problem's atol (rtol 1e-7, as EvalPlus), else ==), within a time
limit (20 s per problem for all inputs, 4 s per call). Code: the last ```python block after </think>; if it does not
define the entry point, the prompt is prepended. Every program runs in its own subprocess (cwd = a temp dir).
usage: heplus_grade.py <rows.jsonl> [<rows.jsonl> ...]   -> writes <rows>.graded.jsonl and prints pass rates."""
import gzip, json, os, re, subprocess, sys, tempfile

HE = {r["task_id"]: r for r in (json.loads(l) for l in gzip.open(os.environ["HEPLUS"], "rt"))}
RUNNER = r'''
import json, sys, copy, signal, math
import numpy as np
src_c, src_s, ep, inputs, atol = json.load(open(sys.argv[1]))
def load(src):
    g = {}
    exec(src, g)
    return g[ep]
def alarm(s, f): raise TimeoutError()
signal.signal(signal.SIGALRM, alarm)
def same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        try: return bool(np.isclose(a, b, rtol=1e-07, atol=atol)) or a == b
        except Exception: return a == b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b) and type(a) == type(b):
        return all(same(x, y) for x, y in zip(a, b))
    return a == b
ref = load(src_c)
try:
    cand = load(src_s)
except BaseException as e:
    print(json.dumps({"pass": False, "why": "load:" + type(e).__name__})); sys.exit()
for k, inp in enumerate(inputs):
    try:
        signal.alarm(4); exp = ref(*copy.deepcopy(inp)); signal.alarm(0)
    except BaseException:
        signal.alarm(0); continue          # canonical failed on this input: skip it
    try:
        signal.alarm(4); got = cand(*copy.deepcopy(inp)); signal.alarm(0)
    except BaseException as e:
        signal.alarm(0); print(json.dumps({"pass": False, "why": f"err@{k}:" + type(e).__name__})); sys.exit()
    if not same(got, exp):
        print(json.dumps({"pass": False, "why": f"wrong@{k}"})); sys.exit()
print(json.dumps({"pass": True, "why": "ok"}))
'''


def extract(text):
    post = text.split("</think>")[-1] if "</think>" in text else ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", post, re.S)
    return blocks[-1] if blocks else None


def grade(task_id, text, tmp):
    p = HE[task_id]
    code = extract(text)
    if code is None:
        return {"pass": False, "why": "no_code"}
    if not re.search(rf"def\s+{re.escape(p['entry_point'])}\s*\(", code):
        code = p["prompt"] + code
    inputs = p["base_input"] + p["plus_input"]
    fn = os.path.join(tmp, "job.json")
    json.dump([p["prompt"] + p["canonical_solution"], code, p["entry_point"], inputs, p.get("atol", 0) or 0], open(fn, "w"))
    rf = os.path.join(tmp, "runner.py")
    open(rf, "w").write(RUNNER)
    try:
        r = subprocess.run([sys.executable, "-I", rf, fn], capture_output=True, text=True, timeout=20, cwd=tmp)
        return json.loads(r.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        return {"pass": False, "why": "timeout"}
    except Exception as e:
        return {"pass": False, "why": "runner:" + type(e).__name__}


if __name__ == "__main__":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.environ["M4B"])
    for path in sys.argv[1:]:
        rows = [json.loads(l) for l in open(path)]
        out = []
        with tempfile.TemporaryDirectory() as tmp:
            for r in rows:
                text = tok.decode(r["ids"], skip_special_tokens=False)
                g = grade(r["task_id"], text, tmp)
                out.append({k: r[k] for k in ("arm", "idx", "task_id", "n_tokens", "hit_cap", "think_closed")} | g)
        with open(path.replace(".jsonl", ".graded.jsonl"), "w") as f:
            for o in out:
                f.write(json.dumps(o) + "\n")
        n = len(out); k = sum(o["pass"] for o in out)
        why = {}
        for o in out:
            why[o["why"].split("@")[0]] = why.get(o["why"].split("@")[0], 0) + 1
        print(json.dumps({"file": os.path.basename(path), "n": n, "pass": k, "rate": k / n,
                          "cap_rate": sum(o["hit_cap"] for o in out) / n, "why": why}))

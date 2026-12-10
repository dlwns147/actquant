"""E-0085: variable tracking and json_kv generators + scorers, copied verbatim from E-0083/code/tasks83.py (make functions, fit, scorers)."""
import random, re, string, uuid


def uid(r):
    import uuid
    return str(uuid.UUID(int=r.getrandbits(128), version=4))


def ntok(tok, s):
    return len(tok(s, add_special_tokens=False).input_ids)


def fit(tok, make, L, gen, start):
    """Largest size whose user text + gen tokens fits in L (RULER's rule), by proportional search on one seed."""
    n = start
    for _ in range(12):
        t = ntok(tok, make(random.Random(0), n)[0]) + gen
        if L * 0.985 <= t <= L:
            return n
        n = max(1, int(n * (L * 0.993) / t))
    while ntok(tok, make(random.Random(0), n)[0]) + gen > L:
        n = int(n * 0.99)
    return n


def _vt(r, n, k):
    vs = []
    while len(vs) < 5:
        x = "".join(r.choices(string.ascii_uppercase, k=k))
        if x not in vs:
            vs.append(x)
    val = r.randint(10000, 99998)
    ch = [f"VAR {vs[0]} = {val}"] + [f"VAR {vs[i + 1]} = VAR {vs[i]} " for i in range(4)]
    s = ["The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.\n"] * n
    for j, p in enumerate(sorted(r.sample(range(n), 5))):
        s.insert(p + j, ch[j])
    u = ("Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n" + " ".join(s).replace(". \n", ".\n")
         + f"\nQuestion: Find all variables that are assigned the value {val} in the text above.")
    return u, f"Answer: According to the chain(s) of variable assignment in the text above, 5 variables are assigned the value {val}, they are:", vs


def vt(r, n):
    eu, ep, ev = _vt(r, 10, 3)
    u, p, vs = _vt(r, n, 5)
    return eu + " " + ep + " " + " ".join(ev) + "\n\n\n" + u, p, vs, "\nQuestion: Find all variables"


def json_kv(r, n, depth=None):
    kv = [(uid(r), uid(r)) for _ in range(n)]
    i = r.randrange(n) if depth is None else int(round(depth * (n - 1)))
    d = [kv[j] for j in r.sample([j for j in range(n) if j != i], 2)]
    u = ("JSON data:\n{\n" + ",\n".join(f'    "{k}": "{v}"' for k, v in kv) + "\n}\n\nExtract the value corresponding to the specified key in the JSON "
         "object below.\n\n" + "\n\n".join(f"Key: {k}\nCorresponding value: {v}" for k, v in d) + f"\n\nKey: {kv[i][0]}")
    return u, "Corresponding value:", [kv[i][1]], "\n\nExtract the value corresponding"


def norm(s):
    s = "".join(c for c in s.lower() if c not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def parse_output(output, prefix="Answer:"):           # HELMET utils.parse_output, verbatim
    def ls(s, sub):
        return re.sub(f"^{re.escape(sub)}", "", s, flags=re.IGNORECASE)
    for pat in [re.compile(f"(?:{prefix})(.*)(?:\n|$)", flags=re.IGNORECASE), re.compile(r"(?:^)(.*)(?:\n|$)")]:
        m = pat.search(output)
        if m is not None:
            return ls(m[1].strip(), prefix).strip()


CAPS = dict(vt=60, json_kv=100)      # E-0083 non-thinking caps (also the size reserve of fit)


def score(task, text, gold):
    if task == "vt":
        return sum(a.lower() in text.lower() for a in gold) / len(gold)
    p = parse_output(text, "corresponding value:") or ""
    return float(any(norm(a) in norm(t) for a in gold for t in (text, p)))


def build(task, L, n, tok, seed):
    mk = dict(vt=vt, json_kv=json_kv)[task]; size = fit(tok, mk, L, CAPS[task], max(60, L // 60)); its = []
    for i in range(n):
        r = random.Random(seed * 1000 + i); s = size
        while True:
            st = r.getstate(); a = mk(r, s, (i % 6) / 5) if task == "json_kv" else mk(r, s)
            if ntok(tok, a[0]) + CAPS[task] <= L:
                break
            r.setstate(st); s = int(s * 0.995)
        its.append(dict(id=f"{task}|s{seed}|{i}", task=task, u=a[0], prefix=a[1], gold=a[2]))
    return its
